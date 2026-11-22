#include "tracking/two_stage.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <opencv2/flann.hpp>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <set>

namespace tracking {
namespace scan_yaw {
bool heading(const gtsam::Rot3 &previous, const gtsam::Rot3 &current,
             double &yaw, Eigen::Vector3d &jacobian) {
    const Eigen::Vector3d x = previous.between(current).matrix().col(0);
    const double horizontal = x.head<2>().squaredNorm();
    if (horizontal < 1e-8)
        return false;
    yaw = std::atan2(x.y(), x.x());
    jacobian = previous * Eigen::Vector3d(-x.x()*x.z()/horizontal, -x.y()*x.z()/horizontal, 1.);
    return true;
}
double conditional_ratio(const Mat6 &scan_h, const Eigen::Vector3d &yaw_jacobian,
                         const gtsam::Rot3 &previous, double &reference) {
    const Eigen::Matrix<double,3,2> axes = previous.matrix().leftCols<2>();
    reference = .5 * (axes.transpose() * scan_h.topLeftCorner<3,3>() * axes).trace();
    const Eigen::SelfAdjointEigenSolver<Mat6> eig(scan_h);
    if (!(reference > 0.) || eig.info() != Eigen::Success)
        return NAN;
    // Minimize d' H d subject to J_yaw d = 1, allowing all other DOFs to move.
    const Vec6 projected = eig.eigenvectors().topRows<3>().transpose() * yaw_jacobian;
    const double cutoff = 1e-10 * eig.eigenvalues().maxCoeff();
    double compliance = 0.;
    for (int i = 0; i < 6; ++i) {
        if (eig.eigenvalues()[i] > cutoff)
            compliance += projected[i] * projected[i] / eig.eigenvalues()[i];
        else if (std::abs(projected[i]) > 1e-8)
            return 0.;
    }
    return 1. / (compliance * reference);
}
} // namespace scan_yaw
namespace {
using V3 = Eigen::Vector3d;
using V2 = Eigen::Vector2d;
using Cloud = std::vector<V3>;
using J3 = Eigen::Matrix<double, 3, 6>;
constexpr double deg = 180. / 3.141592653589793;
constexpr double long_scan_gap_s = 1.;
Pose scale_motion(const Pose &p, double ratio) { return Pose::Expmap(ratio * Pose::Logmap(p)); }
Pose update(const Pose &p, const Vec6 &d) {
    return Pose(gtsam::Rot3::Expmap(d.head<3>()).compose(p.rotation()), p.translation() + d.tail<3>());
}
double angle(const Pose &p) { return deg * gtsam::Rot3::Logmap(p.rotation()).norm(); }
J3 rigid_jacobian(const V3 &rotated) {
    J3 j;
    j.leftCols<3>() = -skew(rotated);
    j.rightCols<3>().setIdentity();
    return j;
}
Cloud voxel(const Cloud &input, double size) {
    struct Choice {
        double distance;
        V3 point;
    };
    std::map<std::array<long, 3>, Choice> cells;
    for (const auto &p : input) {
        const V3 scaled = p / size, lower = scaled.array().floor();
        const double d = (scaled - lower - V3::Constant(.5)).squaredNorm();
        std::array<long, 3> key{long(lower.x()), long(lower.y()), long(lower.z())};
        auto [it, inserted] = cells.emplace(key, Choice{d, p});
        if (!inserted && d < it->second.distance)
            it->second = {d, p};
    }
    Cloud out;
    out.reserve(cells.size());
    for (const auto &c : cells)
        out.push_back(c.second.point);
    return out;
}
Cloud prepare(const Packet &packet, const Pose &extrinsic, bool fusion) {
    Cloud points;
    for (const auto &point : packet.points) {
        const auto &p = point.xyz;
        const double radius = p.head<2>().norm();
        if (radius <= 2 || radius >= (fusion ? 35 : 40))
            continue;
        if (fusion) {
            const auto b = extrinsic.transformFrom(p);
            if (b.x() > 2 && b.x() < 12 && std::abs(b.y()) < 1.3 && b.z() > .35)
                continue;
        }
        points.push_back(p);
    }
    return voxel(points, fusion ? .5 : .3);
}
bool keyframe_motion(const Pose &reference, const Pose &candidate) {
    const Pose motion = reference.between(candidate);
    return motion.translation().norm() >= 1. || angle(motion) >= 5.;
}
class History {
    struct Entry {
        int frame;
        Pose pose;
        Cloud cloud;
    };
    std::deque<Entry> scans;
    Cloud map;
    bool dirty = true;

  public:
    // A zero radius selects the last four registered scans.
    bool add(int frame, Cloud points, const Pose &world_scan, double radius = 0.) {
        if (radius > 0. && !scans.empty()) {
            if (!keyframe_motion(scans.back().pose, world_scan))
                return false;
            scans.erase(std::remove_if(scans.begin(), scans.end(), [&](const Entry &s) {
                return (s.pose.translation() - world_scan.translation()).norm() > radius;
            }), scans.end());
        }
        for (auto &p : points)
            p = world_scan.transformFrom(p);
        scans.push_back({frame, world_scan, std::move(points)});
        // Bound repeated turns in place as well as ordinary translation.
        if (scans.size() > (radius > 0. ? 256u : 4u))
            scans.pop_front();
        dirty = true;
        return true;
    }
    const Cloud &target(int frame, double size, bool expire_by_frame = true) {
        while (expire_by_frame && !scans.empty() && scans.front().frame < frame - 4) {
            scans.pop_front();
            dirty = true;
        }
        if (dirty) {
            Cloud points;
            for (const auto &s : scans) {
                if (s.frame >= frame)
                    throw std::logic_error("history includes current or future scan");
                points.insert(points.end(), s.cloud.begin(), s.cloud.end());
            }
            map = voxel(points, size);
            dirty = false;
        }
        return map;
    }
    int count() const { return scans.size(); }
};
// Exact tree search in image (2D) or world (3D) coordinates.
class Index {
    cv::Mat data;
    cv::flann::Index tree;

  public:
    Index(const Cloud &points, int dims) : data(points.size(), dims, CV_32F) {
        for (int i = 0; i < data.rows; ++i)
            for (int j = 0; j < dims; ++j)
                data.at<float>(i, j) = points[i][j];
        cv::flann::IndexParams params;
        params.setAlgorithm(cvflann::FLANN_INDEX_KDTREE_SINGLE);
        tree.build(data, params);
    }
    void nearest(const V3 &p, int k, int *ids, float *dist2) {
        float v[3] = {float(p.x()), float(p.y()), float(p.z())};
        cv::Mat query(1, data.cols, CV_32F, v), idx(1, k, CV_32S, ids), ds(1, k, CV_32F, dist2);
        tree.knnSearch(query, idx, ds, k, cv::flann::SearchParams(-1));
    }
};
struct Plane {
    V3 center, normal, eigen;
};
Plane plane(const Cloud &cloud, const int *indices, int k) {
    V3 c = V3::Zero();
    for (int j = 0; j < k; ++j)
        c += cloud[indices[j]];
    c /= k;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (int j = 0; j < k; ++j) {
        const V3 d = cloud[indices[j]] - c;
        cov.noalias() += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov / k);
    return {c, eig.eigenvectors().col(0), eig.eigenvalues()};
}
double median(std::vector<double> v) {
    if (v.empty())
        throw std::logic_error("empty median");
    std::sort(v.begin(), v.end());
    return .5 * (v[v.size() / 2] + v[(v.size() - 1) / 2]);
}
using Match = std::pair<V2, V2>;
std::vector<std::optional<V3>> depths(const Packet &packet, const Pose &camera_lidar, const Calibration &c,
                                      const std::vector<Match> &matches, bool current) {
    Cloud xyz, uv;
    for (const auto &p : packet.points) {
        const auto pc = camera_lidar.transformFrom(p.xyz);
        if (pc.z() <= .5 || pc.z() >= 60)
            continue;
        const auto q = project(pc, c.K);
        if (q.x() < 0 || q.x() >= c.image_width || q.y() < 0 || q.y() >= c.image_height)
            continue;
        xyz.push_back(pc);
        uv.emplace_back(q.x(), q.y(), 0);
    }
    std::vector<std::optional<V3>> result(matches.size());
    if (uv.size() < 12)
        return result;
    Index tree(uv, 2);
    const Eigen::Matrix3d inv = c.K.inverse();
    for (size_t i = 0; i < matches.size(); ++i) {
        const V2 &pixel = current ? matches[i].second : matches[i].first;
        int ids[12];
        float d[12];
        tree.nearest({pixel.x(), pixel.y(), 0}, 12, ids, d);
        if (d[0] >= 64 || d[11] >= 576)
            continue;
        const auto pl = plane(xyz, ids, 12);
        if (pl.eigen[0] >= .025 * std::max(1e-12, pl.eigen.sum()) || pl.eigen[1] <= 1e-5 ||
            pl.eigen[0] >= .08 * .08)
            continue;
        const V3 ray = inv * V3(pixel.x(), pixel.y(), 1);
        if (std::abs(ray.dot(pl.normal)) <= .15)
            continue;
        const double z = pl.normal.dot(pl.center) / ray.dot(pl.normal);
        std::vector<double> zs;
        for (int id : ids)
            zs.push_back(xyz[id].z());
        const double med = median(zs);
        const auto mm = std::minmax_element(zs.begin(), zs.end());
        if (*mm.second - *mm.first < .35 * med && z > .5 && z < 45 && z > .7 * med && z < 1.35 * med)
            result[i] = z * ray;
    }
    return result;
}
struct SurfaceMatch {
    V3 point, center, normal;
    double sigma;
};
struct Support {
    int nearby = 0, pairs = 0;
    std::vector<SurfaceMatch> rows;
};
Support associate(const Cloud &source, const Cloud &target, Index &tree, const Pose &world_source,
                  bool fusion) {
    Support out;
    for (const auto &p : source) {
        const V3 world = world_source.transformFrom(p);
        int ids[8];
        float ds[8];
        tree.nearest(world, 8, ids, ds);
        if (ds[0] >= (fusion ? 1. : .49))
            continue;
        ++out.nearby;
        if (!fusion && ds[7] >= 1.44)
            continue;
        auto pl = plane(target, ids, 8);
        if (pl.eigen[0] >= .08 * std::max(pl.eigen.sum(), 1e-12) || pl.eigen[1] <= (fusion ? .003 : .001))
            continue;
        if (fusion && std::abs(pl.normal.dot(world - pl.center)) >= 1.)
            continue;
        out.rows.push_back({p, pl.center, pl.normal, std::sqrt(std::max(0., pl.eigen[0])) + .035});
    }
    out.pairs = out.rows.size();
    if (!fusion && out.pairs > 1200) {
        std::vector<SurfaceMatch> sampled;
        sampled.reserve(1200);
        for (int i = 0; i < 1200; ++i)
            sampled.push_back(out.rows[size_t(i) * (out.pairs - 1) / 1199]);
        out.rows = std::move(sampled);
    }
    return out;
}
struct Equations {
    Mat6 h = Mat6::Zero();
    Vec6 g = Vec6::Zero();
    double cost = 0;
    void add(double e, const Eigen::Matrix<double, 1, 6> &j, double huber) {
        const double a = std::abs(e), w = a <= huber ? 1. : huber / a;
        cost += a <= huber ? .5 * e * e : huber * (a - .5 * huber);
        h.noalias() += w * j.transpose() * j;
        g.noalias() += j.transpose() * (w * e);
    }
};
struct PixelMatch {
    V3 p;
    V2 uv;
    bool backward;
};
V2 pixel_error(const V3 &p, const V2 &uv, const Eigen::Matrix3d &k) {
    if (p.z() <= .05)
        return V2::Constant(1e5);
    return project(p, k) - uv;
}
Equations visual_model(const std::vector<PixelMatch> &observations, const std::vector<SurfaceMatch> &planes,
                       const Calibration &c, const Pose &previous, const Pose &body, bool joint) {
    Equations model;
    const Pose camera = body.compose(c.body_camera), prev_camera = previous.compose(c.body_camera);
    const double sigma = joint ? .8 : 1., huber = joint ? 1. : .8;
    for (const auto &obs : observations) {
        V3 point;
        J3 jac;
        if (obs.backward) {
            const V3 rotated = body.rotation() * c.body_camera.transformFrom(obs.p);
            point = prev_camera.transformTo(V3(rotated + body.translation()));
            jac = prev_camera.rotation().matrix().transpose() * rigid_jacobian(rotated);
        } else {
            const V3 world = prev_camera.transformFrom(obs.p);
            point = camera.transformTo(world);
            jac = -camera.rotation().matrix().transpose() * rigid_jacobian(world - body.translation());
        }
        if (point.z() <= .05) {
            model.cost = INFINITY;
            return model;
        }
        const V2 err = pixel_error(point, obs.uv, c.K) / sigma;
        Eigen::Matrix<double, 2, 3> proj;
        proj.leftCols<2>() = c.K.topLeftCorner<2, 2>() / point.z();
        proj.col(2) = -proj.leftCols<2>() * point.head<2>() / point.z();
        const Eigen::Matrix<double, 2, 6> j = proj * jac / sigma;
        for (int k = 0; k < 2; ++k)
            model.add(err[k], j.row(k), huber);
    }
    for (const auto &m : planes) {
        const V3 rot = body.rotation() * m.point;
        model.add(m.normal.dot(rot + body.translation() - m.center) / m.sigma,
                  m.normal.transpose() * rigid_jacobian(rot) / m.sigma, 1.);
    }
    return model;
}
Pose fit_visual(const std::vector<PixelMatch> &pixels, const std::vector<SurfaceMatch> &planes,
                const Calibration &c, const Pose &previous, Pose current, bool joint) {
    auto model = visual_model(pixels, planes, c, previous, current, joint);
    double lambda = 1e-6;
    for (int i = 0; i < (joint ? 15 : 20); ++i) {
        Mat6 h = model.h;
        h.diagonal().array() += lambda * std::max(1., model.h.trace() / 6);
        const Vec6 step = h.ldlt().solve(-model.g);
        if (!step.allFinite() || step.norm() < 1e-9)
            break;
        auto candidate = update(current, step);
        auto next = visual_model(pixels, planes, c, previous, candidate, joint);
        if (next.cost < model.cost) {
            const double gain = model.cost - next.cost;
            model = next;
            current = candidate;
            lambda = std::max(1e-12, lambda * .3);
            if (gain < 1e-7 * std::max(1., model.cost))
                break;
        } else
            lambda *= 10;
    }
    return current;
}
double forward_median(const std::vector<PixelMatch> &pixels, const Calibration &c, const Pose &previous,
                      const Pose &current) {
    const Pose motion = current.compose(c.body_camera).between(previous.compose(c.body_camera));
    std::vector<double> errors;
    for (const auto &obs : pixels)
        if (!obs.backward)
            errors.push_back(pixel_error(motion.transformFrom(obs.p), obs.uv, c.K).norm());
    return median(errors);
}
double normal_fraction(const Support &support) {
    if (support.rows.empty())
        return 0;
    Eigen::Matrix3d gram = Eigen::Matrix3d::Zero();
    for (const auto &m : support.rows)
        gram.noalias() += m.normal * m.normal.transpose();
    return Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(gram).eigenvalues()[0] / gram.trace();
}
// Local body coordinates ordered as roll, pitch, height, heading, X, Y.
Vec6 coordinates(const Pose &relative) {
    const V3 a = relative.rotation().rpy(), t = relative.translation();
    Vec6 q;
    q << a.x(), a.y(), t.z(), a.z(), t.x(), t.y();
    return q;
}
Pose body_pose(const Vec6 &q) {
    return Pose(gtsam::Rot3::RzRyRx(q[0], q[1], q[3]), V3(q[4], q[5], q[2]));
}
// Columns map coordinate changes to a world-left rotation and an additive
// world translation at the sensor origin. Rotation includes the lever arm.
Mat6 coordinate_jacobian(const Pose &previous, const Vec6 &q, const Pose &extrinsic) {
    const auto heading = previous.rotation().compose(gtsam::Rot3::Rz(q[3]));
    Mat6 j = Mat6::Zero();
    j.block<3,1>(0,0) = heading.compose(gtsam::Rot3::Ry(q[1])).matrix().col(0);
    j.block<3,1>(0,1) = heading.matrix().col(1);
    j.block<3,1>(0,3) = previous.rotation().matrix().col(2);
    const V3 lever = previous.rotation() * (body_pose(q).rotation() * extrinsic.translation());
    j.bottomRows<3>() = -skew(lever) * j.topRows<3>();
    j.block<3,1>(3,2) = previous.rotation().matrix().col(2);
    j.block<3,2>(3,4) = previous.rotation().matrix().leftCols<2>();
    return j;
}

Eigen::Matrix3d horizontal_information(const Mat6 &pixel_h, const Pose &previous,
                                       const Pose &motion, double ratio) {
    // Transport image-time curvature to scan-time relative-body coordinates.
    // Perturb the inverse time map in the same tangent as visual_model().
    const Vec6 q = coordinates(scale_motion(motion, ratio));
    Mat6 j;
    for (int k = 0; k < 6; ++k) {
        Vec6 plus = q, minus = q;
        plus[k] += 1e-6;
        minus[k] -= 1e-6;
        const Pose a = previous.compose(scale_motion(body_pose(plus), 1. / ratio));
        const Pose b = previous.compose(scale_motion(body_pose(minus), 1. / ratio));
        j.block<3,1>(0,k) = gtsam::Rot3::Logmap(a.rotation().compose(b.rotation().inverse())) / 2e-6;
        j.block<3,1>(3,k) = (a.translation() - b.translation()) / 2e-6;
    }
    const Mat6 h = j.transpose() * pixel_h * j;
    const Eigen::Matrix3d nuisance = h.topLeftCorner<3,3>();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(nuisance);
    if (eig.info() != Eigen::Success)
        return Eigen::Matrix3d::Zero();
    const auto inv = eig.eigenvalues().unaryExpr([&](double v) {
        return v > 1e-10 * nuisance.trace() ? 1./v : 0.;
    }).eval();
    const Eigen::Matrix3d cross = eig.eigenvectors().transpose() * h.topRightCorner<3,3>();
    // Plane residuals are measured in metres. The pixel model uses unit pixel sigma.
    return .04 * .04 * (h.bottomRightCorner<3,3>() - cross.transpose() * inv.asDiagonal() * cross);
}
struct Visual {
    Pose pose;
    Mat6 pixel_h = Mat6::Zero();
    bool observed = false, refined = false;
    int forward = 0, backward = 0;
    std::string reason = "pnp_prediction";
};
Visual estimate_visual(const Dataset &data, const Frontend &front, int i, const std::vector<Match> &matches,
                       const Pose &previous, const Pose &seed, const Cloud &target, double dt,
                       std::ostream &trace) {
    const auto &c = data.calibration;
    Visual v;
    v.pose = previous.compose(seed);
    if (!front.initialized[i])
        return v;
    auto scan_in_body = [&](int frame, const Pose &motion) {
        const auto &t = data.pairs[frame];
        return scale_motion(motion, (t.lidar_us - t.camera_us) * 1e-6 / dt).compose(c.body_lidar);
    };
    const auto depths_for = [&](int frame, bool current) {
        return depths(front.packets[frame], c.body_camera.between(scan_in_body(frame, seed)), c, matches,
                      current);
    };
    const auto a = depths_for(i - 1, false), b = depths_for(i, true);
    auto curr_prev = v.pose.compose(c.body_camera).between(previous.compose(c.body_camera));
    std::vector<PixelMatch> pixels;
    std::set<std::pair<int, int>> cells;
    for (size_t j = 0; j < matches.size(); ++j) {
        const auto &[from, to] = matches[j];
        if (!a[j] || pixel_error(curr_prev.transformFrom(*a[j]), to, c.K).norm() >= 2)
            continue;
        pixels.push_back({*a[j], to, false});
        ++v.forward;
        cells.emplace(int(from.x() / 128), int(from.y() / 100));
        if (b[j] && pixel_error(curr_prev.transformTo(*b[j]), from, c.K).norm() < 2.5) {
            pixels.push_back({*b[j], from, true});
            ++v.backward;
        }
    }
    if (v.forward < 40 || cells.size() < 6) {
        v.reason = "insufficient_visual_support";
        return v;
    }
    const auto fitted = fit_visual(pixels, {}, c, previous, v.pose, false);
    const auto delta = previous.between(fitted);
    if (delta.translation().norm() > std::max(.5, 2 * dt) || angle(delta) > std::max(10., 45 * dt) ||
        forward_median(pixels, c, previous, fitted) > 1.5) {
        v.reason = "visual_fit_rejected";
        return v;
    }
    v.pixel_h = visual_model(pixels, {}, c, previous, fitted, false).h;
    v.observed = true;
    v.pose = fitted;
    v.reason = "visual_only";
    Cloud source = prepare(front.packets[i], c.body_lidar, false);
    if (source.size() < 100 || target.size() < 100) {
        v.reason = "insufficient_cloud";
        return v;
    }
    const Pose body_scan = scan_in_body(i, delta);
    for (auto &p : source)
        p = body_scan.transformFrom(p);
    Index tree(target, 3);
    for (int outer = 0; outer < 2; ++outer) {
        const auto support = associate(source, target, tree, v.pose, false);
        bool accepted = false;
        double reproj = NAN, dt_m = NAN, dr_deg = NAN;
        const char *decision = "insufficient_pairs";
        if (support.pairs >= 150) {
            const auto trial = fit_visual(pixels, support.rows, c, previous, v.pose, true);
            const auto correction = fitted.between(trial);
            reproj = forward_median(pixels, c, previous, trial);
            dt_m = correction.translation().norm();
            dr_deg = angle(correction);
            if (reproj > 1.5)
                decision = "pixel_median";
            else if (dt_m > .35)
                decision = "translation_correction";
            else if (dr_deg > 4)
                decision = "rotation_correction";
            else {
                decision = "accepted";
                accepted = true;
            }
            if (accepted) {
                v.pose = trial;
                v.refined = true;
                v.reason = "refined";
            }
        }
        trace << i << ",visual,0," << outer << ',' << source.size() << ',' << target.size() << ','
              << support.nearby << ',' << support.pairs << ',' << support.rows.size() << ','
              << normal_fraction(support) << ',' << accepted << ',' << decision << ',' << reproj << ',' << dt_m
              << ',' << dr_deg << '\n';
        if (!accepted)
            break;
    }
    return v;
}
struct Fit {
    Pose pose;
    bool accepted = false;
    int pairs = 0;
    double rmse = NAN, ratio = 0;
    std::string reason = "insufficient_cloud";
    double yaw_ratio = NAN, yaw_information = 0.;
};
Fit register_scan(int frame, int attempt, const Cloud &source, const Cloud &target, const Pose &initial,
                  const Pose &previous_body, const Pose &expected, const Pose &extrinsic, bool use_xy,
                  double image_dt, double scan_dt, std::ostream &trace, bool projected,
                  const Eigen::Matrix3d &visual_information) {
    Fit fit;
    fit.pose = initial;
    if (target.size() < 8 || source.empty())
        return fit;
    Index tree(target, 3);
    const auto axes = previous_body.rotation().matrix().leftCols<2>().transpose().eval();
    const V3 lidar_to_body = extrinsic.inverse().translation();
    const double xy_weight = .04 / (.005 * std::max(1., image_dt / .5));
    double expected_yaw = 0.;
    V3 yaw_jacobian;
    const bool yaw_observed = !projected && use_xy &&
        scan_yaw::heading(previous_body.rotation(), expected.rotation(), expected_yaw, yaw_jacobian);
    Vec6 q = coordinates(previous_body.between(initial.compose(extrinsic.inverse())));
    const Vec6 q_expected = coordinates(previous_body.between(expected));
    Vec6 scales;
    scales << M_PI/180., M_PI/180., .05, M_PI/180., .05, .05;
    Mat6 initial_space = Mat6::Identity();
    for (int iter = 0; iter <= 20; ++iter) {
        const auto s = associate(source, target, tree, fit.pose, true);
        fit.pairs = s.pairs;
        fit.ratio = double(s.pairs) / source.size();
        const bool enough = s.nearby >= 500 && s.pairs >= 400;
        trace << frame << ",scan," << attempt << ',' << iter << ',' << source.size() << ',' << target.size()
              << ',' << s.nearby << ',' << s.pairs << ',' << s.rows.size() << ',' << normal_fraction(s) << ','
              << enough << ',' << (enough ? "linearized" : "insufficient_pairs") << ",,,\n";
        if (!enough) {
            fit.rmse = NAN;
            fit.reason = "insufficient_pairs";
            return fit;
        }
        Equations model;
        const Mat6 basis = coordinate_jacobian(previous_body, q, extrinsic);
        double sse = 0;
        for (const auto &m : s.rows) {
            const V3 rotated = fit.pose.rotation() * m.point;
            const double e = m.normal.dot(rotated + fit.pose.translation() - m.center);
            Eigen::Matrix<double,1,6> row = m.normal.transpose() * rigid_jacobian(rotated);
            if (projected) {
                row = (row * basis).eval();
                const bool ground_like = std::abs(m.normal.dot(previous_body.rotation().matrix().col(2))) >= .8660254;
                if (ground_like)
                    row.tail<3>().setZero();
                else
                    row.head<3>().setZero();
            }
            model.add(e, row, .05);
            sse += e * e;
        }
        fit.rmse = std::sqrt(sse / s.pairs);
        if (iter == 20) break;
        double heading = 0.;
        if (yaw_observed && scan_yaw::heading(previous_body.rotation(),
                fit.pose.rotation().compose(extrinsic.rotation().inverse()), heading, yaw_jacobian)) {
            if (iter == 0) {
                // Freeze the gate per attempt. Only scan rows contribute to its geometry.
                double reference = 0.;
                fit.yaw_ratio = scan_yaw::conditional_ratio(model.h, yaw_jacobian, previous_body.rotation(), reference);
                if (fit.yaw_ratio < scan_yaw::weak_ratio)
                    fit.yaw_information = scan_yaw::visual_ratio * reference;
            }
            if (fit.yaw_information > 0.) {
                const double residual = std::atan2(std::sin(heading-expected_yaw),std::cos(heading-expected_yaw));
                model.h.topLeftCorner<3,3>().noalias() += fit.yaw_information * yaw_jacobian * yaw_jacobian.transpose();
                model.g.head<3>().noalias() += fit.yaw_information * residual * yaw_jacobian;
            }
        }
        if (projected && use_xy) {
            V3 e = q.tail<3>() - q_expected.tail<3>();
            e.x() = std::remainder(e.x(), 2. * M_PI);
            model.h.bottomRightCorner<3,3>() += visual_information;
            model.g.tail<3>() += visual_information * e;
        } else if (use_xy) {
            const V3 lever = fit.pose.rotation() * lidar_to_body;
            const V2 e = xy_weight * axes * (fit.pose.translation() + lever - expected.translation());
            const Eigen::Matrix<double, 2, 6> j = xy_weight * axes * rigid_jacobian(lever);
            model.h.noalias() += j.transpose() * j;
            model.g.noalias() += j.transpose() * e;
        }
        if (!use_xy && !projected) {
            const V3 lever = fit.pose.rotation() * lidar_to_body;
            const auto left = previous_body.rotation().matrix().col(1).eval();
            const double weight = .04 / (.005 * std::max(1., scan_dt / .5));
            const double error = weight * left.dot(fit.pose.translation()+lever-previous_body.translation());
            const Eigen::Matrix<double,1,6> row = weight * left.transpose() * rigid_jacobian(lever);
            model.h.noalias() += row.transpose()*row;
            model.g.noalias() += row.transpose()*error;
        }
        const double damping = 1e-6 * std::max(1., model.h.trace() / 6);
        Vec6 step;
        if (projected) {
            const Mat6 scaled = scales.asDiagonal() * model.h * scales.asDiagonal();
            const Mat6 h = initial_space * scaled * initial_space;
            Eigen::SelfAdjointEigenSolver<Mat6> eig(h);
            if (eig.info() != Eigen::Success || eig.eigenvalues().maxCoeff() <= 0.) {
                fit.reason = "no_observable_direction";
                return fit;
            }
            const double cutoff = eig.eigenvalues().maxCoeff() * 1e-3;
            Vec6 inverse = Vec6::Zero(), keep = Vec6::Zero();
            for (int k = 0; k < 6; ++k) {
                const double value = eig.eigenvalues()[k];
                if (value >= cutoff) {
                    inverse[k] = 1. / (value + 1e-6 * h.trace()/6.);
                    keep[k] = 1.;
                }
            }
            if (iter == 0)
                initial_space = eig.eigenvectors() * keep.asDiagonal() * eig.eigenvectors().transpose();
            step = (-scales).asDiagonal() * eig.eigenvectors() * inverse.asDiagonal() *
                eig.eigenvectors().transpose() * initial_space * scales.asDiagonal() * model.g;
        } else {
            Mat6 h = model.h;
            h.diagonal().array() += damping;
            step = h.ldlt().solve(-model.g);
        }
        if (!step.allFinite()) {
            fit.reason = "nonfinite_step";
            return fit;
        }
        // Bound each trial. Total correction is checked relative to the seed.
        const Vec6 physical = projected ? Vec6(basis * step) : step;
        step /= std::max({1., physical.head<3>().norm() * deg / 5., physical.tail<3>().norm()});
        if (physical.head<3>().norm() < 1e-4 && physical.tail<3>().norm() < 1e-3)
            break;
        if (projected) {
            q += step;
            fit.pose = previous_body.compose(body_pose(q)).compose(extrinsic);
        } else {
            fit.pose = update(fit.pose, step);
        }
    }
    const auto corr = initial.between(fit.pose);
    if (fit.rmse >= .15)
        fit.reason = "plane_rmse";
    else if (fit.ratio < .65)
        fit.reason = "inlier_ratio";
    else if (corr.translation().norm() >= (scan_dt > long_scan_gap_s ? 2 : 1) ||
             angle(corr) >= (scan_dt > long_scan_gap_s ? 10 : 5))
        fit.reason = "correction";
    else {
        fit.reason = "registered";
        fit.accepted = true;
    }
    return fit;
}
std::ofstream log_file(const std::filesystem::path &p) {
    std::ofstream f(p);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f << std::setprecision(16);
    return f;
}
} // namespace
int run_two_stage(const Dataset &data, Frontend &front, const std::filesystem::path &out,
                  const ScanOptions &options) {
    const int n = data.pairs.size();
    const auto &ext = data.calibration.body_lidar;
    std::vector<std::vector<Match>> matches(n);
    for (const auto &track : front.tracks)
        for (size_t j = 1; j < track.pixels.size(); ++j) {
            const auto &a = track.pixels[j - 1];
            const auto &b = track.pixels[j];
            if (a.frame + 1 == b.frame)
                matches[b.frame].emplace_back(a.uv, b.uv);
        }
    auto trace = log_file(out / "planes.csv"), stats = log_file(out / "two_stage.csv"),
         status = log_file(out / "status.csv");
    trace << "frame,stage,attempt,iteration,source,target,nearby,pairs,used,normal_min_fraction,iteration_pass,"
             "decision,pixel_median_px,correction_m,correction_deg\n";
    stats << "frame,window_begin,pnp,cached,forward,backward,xy,visual_refined,visual_reason,visual_history,"
             "scan_history,scan_attempt,scan_reason,pairs,inlier_ratio,plane_rmse_m,recovery_visual_rotation\n";
    auto attempts = log_file(out / "scan_attempts.csv");
    attempts << "frame,attempt,accepted,reason,pairs,inlier_ratio,plane_rmse_m";
    attempts << ",conditional_yaw_ratio,yaw_factor_information";
    attempts << ",seed_source,yaw_target";
    attempts << '\n';
    status << "frame,local_status,frontend_initialized\n0,anchor,1\n";
    History visual_history, scan_history;
    std::vector<Pose> image(n), visual(n);
    Pose previous_scan = ext, last_scan_increment, world_from_scan_anchor;
    double last_scan_dt = .5;
    std::vector<std::uint8_t> registered(n, false);
    registered[0] = true;
    int count = 1;
    int last_registered_frame = 0;
    int startup_end_frame = -1;
    int xy_count = 0, refined = 0;
    if (front.streamed) front.packets[0].points = data.read_scan(0);
    scan_history.add(0, prepare(front.packets[0], ext, true), previous_scan);
    for (int i = 1; i < n; ++i) {
        if (front.streamed) front.packets[i].points = data.read_scan(i);
        const auto &a = data.pairs[i - 1];
        const auto &b = data.pairs[i];
        const double dt = (b.camera_us - a.camera_us) * 1e-6, scan_dt = (b.lidar_us - a.lidar_us) * 1e-6;
        const double offset = (b.lidar_us - b.camera_us) * 1e-6;
        const Pose seed = front.initial[i - 1].between(front.initial[i]);
        if (i == 1) {
            const Pose first_scan = scale_motion(seed, (a.lidar_us - a.camera_us) * 1e-6 / dt).compose(ext);
            visual_history.add(0, prepare(front.packets[0], ext, false), first_scan);
        }
        const auto &vt = visual_history.target(i, .35);
        const auto &st = scan_history.target(i, .8, false);
        const int vcount = visual_history.count(), scount = scan_history.count();
        const auto v = estimate_visual(data, front, i, matches[i], visual[i - 1], seed, vt, dt, trace);
        visual[i] = v.pose;
        const Pose vm = visual[i - 1].between(v.pose);
        if (v.observed) {
            const auto world_scan = v.pose.compose(scale_motion(vm, offset / dt)).compose(ext);
            visual_history.add(i, prepare(front.packets[i], ext, false), world_scan);
            ++xy_count;
        }
        refined += v.refined;
        const Pose prev_body = previous_scan.compose(ext.inverse());
        const Pose visual_scan_step = scale_motion(vm, scan_dt / dt);
        const Pose expected = prev_body.compose(visual_scan_step);
        Pose prediction = previous_scan.compose(scale_motion(last_scan_increment, scan_dt / last_scan_dt));
        if (v.observed)
            prediction = Pose(prediction.rotation(),
                              expected.translation() - prediction.rotation() * ext.inverse().translation());
        auto src = prepare(front.packets[i], ext, true);
        Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
        if (options.projected && v.observed)
            info = horizontal_information(v.pixel_h, visual[i-1], vm, scan_dt / dt);
        // After a long gap a measured relative motion is a better-supported
        // rotation seed than extrapolating angular velocity across that gap.
        const bool metric_seed = scan_dt > long_scan_gap_s && front.initialized[i];
        const Pose initial = metric_seed ? expected.compose(ext) : prediction;
        const int attempt = 0;
        // Replace only the rotation read by the joint heading factor. XY and the registration seed
        // continue to use the full visual fit at the scan time.
        const bool use_pnp_heading = !options.projected && options.pnp_heading && v.observed;
        const Pose heading_target = use_pnp_heading
            ? Pose(prev_body.rotation().compose(scale_motion(seed, scan_dt / dt).rotation()), expected.translation())
            : expected;
        const auto fit = register_scan(i, attempt, src, st, initial, prev_body, heading_target, ext,
                                       v.observed, dt, scan_dt, trace, options.projected, info);
        attempts << i << ',' << attempt << ',' << fit.accepted << ',' << fit.reason << ',' << fit.pairs
                 << ',' << fit.ratio << ',' << fit.rmse << ',' << fit.yaw_ratio << ',' << fit.yaw_information
                 << ',' << (metric_seed ? "metric_motion" : "prediction") << ','
                 << (fit.yaw_information > 0. ? (use_pnp_heading ? "pnp" : "visual") : "inactive") << '\n';
        const Pose scan = fit.accepted ? fit.pose : prediction;
        const Pose increment = previous_scan.between(scan);
        const bool recovery_visual_rotation = fit.accepted && v.observed && i - last_registered_frame > 2;
        if (fit.accepted) {
            last_scan_increment = increment;
            if (recovery_visual_rotation) {
                // The fitted step also corrects the extrapolation across rejected scans.
                const auto rotation = ext.rotation().inverse().compose(visual_scan_step.rotation()).compose(ext.rotation());
                last_scan_increment = Pose(rotation, increment.translation());
            }
            last_scan_dt = scan_dt;
            last_registered_frame = i;
        }
        if (i == 1) {
            const Pose body_at_image0 =
                previous_scan.compose(scale_motion(increment, (a.camera_us - a.lidar_us) * 1e-6 / scan_dt))
                    .compose(ext.inverse());
            world_from_scan_anchor = body_at_image0.inverse();
        }
        image[i] = world_from_scan_anchor.compose(scan)
                       .compose(scale_motion(increment, -offset / scan_dt))
                       .compose(ext.inverse());
        if (fit.accepted) {
            ++count;
            if (options.rolling_startup && options.map_radius > 0. && startup_end_frame < 0) {
                // Roll the registered window until it spans a keyframe motion from frame zero.
                scan_history.add(i, std::move(src), scan);
                if (count >= ScanOptions::startup_scans && keyframe_motion(ext, scan))
                    startup_end_frame = i;
            } else {
                scan_history.add(i, std::move(src), scan, options.map_radius);
            }
        }
        if (front.streamed) std::vector<RawPoint>().swap(front.packets[i-1].points);
        previous_scan = scan;
        registered[i] = fit.accepted;
        const int frontend_initialized = front.initialized[i];
        status << i << ',' << (fit.accepted ? "registered" : "unavailable") << ',' << frontend_initialized
               << '\n';
        stats << i << ',' << std::max(0, i - 4) << ',' << frontend_initialized << ','
              << front.pnp_stats[i].used_history << ',' << v.forward << ',' << v.backward << ',' << v.observed
              << ',' << v.refined << ',' << v.reason << ',' << vcount << ',' << scount << ',' << attempt << ','
              << fit.reason << ',' << fit.pairs << ',' << fit.ratio << ',' << fit.rmse << ','
              << recovery_visual_rotation << '\n';
    }
    write_tum(out / "visual_trajectory.tum", data, visual);
    write_tum(out / "diagnostic_all_states.tum", data, image);
    std::ifstream all(out / "diagnostic_all_states.tum");
    auto trajectory = log_file(out / "trajectory.tum");
    std::string line;
    for (int i = 0; i < n; ++i) {
        if (!std::getline(all, line))
            throw std::runtime_error("incomplete trajectory");
        if (registered[i])
            trajectory << line << '\n';
    }
    YAML::Node summary;
    summary["requested_frames"] = n;
    summary["processed_windows"] = n - 1;
    summary["exported_frames"] = count;
    if (options.rolling_startup && options.map_radius > 0.)
        summary["map_startup_end_frame"] = startup_end_frame;
    summary["unavailable_windows"] = n - count;
    summary["visual_xy_frames"] = xy_count;
    summary["visual_plane_refined_frames"] = refined;
    summary["coverage_rule"] = "anchor plus accepted scan registrations; pure predictions omitted";
    auto file = log_file(out / "summary.yaml");
    file << summary << '\n';
    return count == n ? 0 : 3;
}
} // namespace tracking
