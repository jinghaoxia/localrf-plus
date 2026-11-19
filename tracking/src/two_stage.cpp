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
class History {
    std::deque<std::pair<int, Cloud>> scans;

  public:
    void add(int frame, Cloud points, const Pose &world_scan) {
        for (auto &p : points)
            p = world_scan.transformFrom(p);
        scans.emplace_back(frame, std::move(points));
    }
    Cloud target(int frame, double size) {
        while (!scans.empty() && scans.front().first < frame - 4)
            scans.pop_front();
        Cloud points;
        for (const auto &[index, cloud] : scans) {
            if (index >= frame)
                throw std::logic_error("history includes current or future scan");
            points.insert(points.end(), cloud.begin(), cloud.end());
        }
        return voxel(points, size);
    }
    int count() const { return scans.size(); }
    void clear() { scans.clear(); }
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
struct Visual {
    Pose pose;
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
// Relative ZYX body coordinates preserve heading and the body origin's X/Y,
// including for a scanner mounted away from the body origin.
std::optional<Pose> tilt_height_update(const Equations &model, const Pose &scan, const Pose &previous,
                                       const Pose &extrinsic, double damping) {
    const Pose body = scan.compose(extrinsic.inverse());
    const Pose relative = previous.between(body);
    const auto angles = relative.rotation().rpy();
    const auto heading = previous.rotation().compose(gtsam::Rot3::Rz(angles.z()));
    Eigen::Matrix<double,6,3> basis = Eigen::Matrix<double,6,3>::Zero();
    basis.block<3,1>(0,0) = heading.compose(gtsam::Rot3::Ry(angles.y())).matrix().col(0);
    basis.block<3,1>(0,1) = heading.matrix().col(1);
    const V3 lever = scan.translation() - body.translation();
    for (int i = 0; i < 2; ++i)
        basis.block<3,1>(3,i) = basis.block<3,1>(0,i).cross(lever);
    basis.block<3,1>(3,2) = previous.rotation().matrix().col(2);
    Eigen::Matrix3d h = basis.transpose() * model.h * basis;
    if (h.fullPivLu().rank() != 3)
        return std::nullopt;
    h.diagonal().array() += damping;
    const V3 delta = h.ldlt().solve(-basis.transpose() * model.g);
    if (!delta.allFinite())
        return std::nullopt;
    const auto rotation = gtsam::Rot3::RzRyRx(angles.x()+delta.x(), angles.y()+delta.y(), angles.z());
    V3 origin = relative.translation();
    origin.z() += delta.z();
    return previous.compose(Pose(rotation,origin)).compose(extrinsic);
}
Fit register_scan(int frame, int attempt, const Cloud &source, const Cloud &target, const Pose &initial,
                  const Pose &previous_body, const Pose &expected, const Pose &extrinsic, bool use_xy,
                  double image_dt, double scan_dt, std::ostream &trace, bool visual_yaw, bool tilt_height_only = false) {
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
    const bool yaw_observed = visual_yaw && use_xy &&
        scan_yaw::heading(previous_body.rotation(), expected.rotation(), expected_yaw, yaw_jacobian);
    Support s;
    for (int iter = 0; iter < 20; ++iter) {
        if (!tilt_height_only || iter == 0)
            s = associate(source, target, tree, fit.pose, true);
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
        double sse = 0;
        for (const auto &m : s.rows) {
            const V3 rotated = fit.pose.rotation() * m.point;
            const double e = m.normal.dot(rotated + fit.pose.translation() - m.center);
            model.add(e, m.normal.transpose() * rigid_jacobian(rotated), .05);
            sse += e * e;
        }
        fit.rmse = std::sqrt(sse / s.pairs);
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
        if (use_xy) {
            const V3 lever = fit.pose.rotation() * lidar_to_body;
            const V2 e = xy_weight * axes * (fit.pose.translation() + lever - expected.translation());
            const Eigen::Matrix<double, 2, 6> j = xy_weight * axes * rigid_jacobian(lever);
            model.h.noalias() += j.transpose() * j;
            model.g.noalias() += j.transpose() * e;
        }
        const double damping = 1e-6 * std::max(1., model.h.trace() / 6);
        Vec6 step;
        Pose proposed;
        if (tilt_height_only) {
            const auto next = tilt_height_update(model, fit.pose, previous_body, extrinsic, damping);
            if (!next) {
                fit.reason = "degenerate_tilt_height";
                return fit;
            }
            proposed = *next;
            step.head<3>() = gtsam::Rot3::Logmap(proposed.rotation().compose(fit.pose.rotation().inverse()));
            step.tail<3>() = proposed.translation() - fit.pose.translation();
        } else {
            Mat6 h = model.h;
            h.diagonal().array() += damping;
            step = h.ldlt().solve(-model.g);
        }
        if (!step.allFinite() || step.head<3>().norm() * deg > 5 || step.tail<3>().norm() > 1) {
            fit.reason = "oversize_step";
            return fit;
        }
        fit.pose = tilt_height_only ? proposed : update(fit.pose, step);
        if (step.head<3>().norm() < 1e-4 && step.tail<3>().norm() < 1e-3)
            break;
    }
    if (tilt_height_only && fit.rmse < .15) {
        double sse = 0.;
        for (const auto &row : s.rows) {
            const double e = row.normal.dot(fit.pose.transformFrom(row.point) - row.center);
            sse += e * e;
        }
        fit.rmse = std::sqrt(sse / s.pairs);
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
int run_two_stage(const Dataset &data, const Frontend &front, const std::filesystem::path &out,
                  bool visual_yaw, bool gap_pnp_retry, bool gap_tilt_retry, bool gap_tilt_height_fit) {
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
             "scan_history,scan_attempt,scan_reason,pairs,inlier_ratio,plane_rmse_m\n";
    auto attempts = log_file(out / "scan_attempts.csv");
    attempts << "frame,attempt,accepted,reason,pairs,inlier_ratio,plane_rmse_m";
    if (visual_yaw) attempts << ",conditional_yaw_ratio,yaw_factor_information";
    if (gap_pnp_retry || gap_tilt_retry) attempts << ",seed_source";
    attempts << '\n';
    status << "frame,local_status,frontend_initialized\n0,anchor,1\n";
    History visual_history, scan_history;
    std::vector<Pose> image(n), visual(n);
    Pose previous_scan = ext, last_scan_increment, world_from_scan_anchor;
    double last_scan_dt = .5;
    std::vector<bool> registered(n, false);
    registered[0] = true;
    int xy_count = 0, refined = 0;
    scan_history.add(0, prepare(front.packets[0], ext, true), previous_scan);
    for (int i = 1; i < n; ++i) {
        const auto &a = data.pairs[i - 1];
        const auto &b = data.pairs[i];
        const double dt = (b.camera_us - a.camera_us) * 1e-6, scan_dt = (b.lidar_us - a.lidar_us) * 1e-6;
        const double offset = (b.lidar_us - b.camera_us) * 1e-6;
        const Pose seed = front.initial[i - 1].between(front.initial[i]);
        if (i == 1) {
            const Pose first_scan = scale_motion(seed, (a.lidar_us - a.camera_us) * 1e-6 / dt).compose(ext);
            visual_history.add(0, prepare(front.packets[0], ext, false), first_scan);
        }
        const auto vt = visual_history.target(i, .35), st = scan_history.target(i, .8);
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
        const Pose expected = prev_body.compose(scale_motion(vm, scan_dt / dt));
        Pose prediction = previous_scan.compose(scale_motion(last_scan_increment, scan_dt / last_scan_dt));
        if (v.observed)
            prediction = Pose(prediction.rotation(),
                              expected.translation() - prediction.rotation() * ext.inverse().translation());
        auto src = prepare(front.packets[i], ext, true);
        auto try_scan = [&](int attempt, const Pose &initial, const char *seed_source, bool use_visual,
                            bool tilt_height_only = false) {
            Fit fit = register_scan(i, attempt, src, st, initial, prev_body, expected, ext, use_visual, dt,
                                    scan_dt, trace, visual_yaw, tilt_height_only);
            attempts << i << ',' << attempt << ',' << fit.accepted << ',' << fit.reason << ',' << fit.pairs
                     << ',' << fit.ratio << ',' << fit.rmse;
            if (visual_yaw) attempts << ',' << fit.yaw_ratio << ',' << fit.yaw_information;
            if (gap_pnp_retry || gap_tilt_retry) attempts << ',' << seed_source;
            attempts << '\n';
            return fit;
        };
        int attempt = 0;
        auto fit = try_scan(attempt, prediction, "prediction", v.observed);
        const bool retry_from_pnp = gap_pnp_retry && scan_dt > long_scan_gap_s &&
            front.initialized[i] && v.reason == "insufficient_visual_support";
        if (!fit.accepted && (v.observed || retry_from_pnp)) {
            ++attempt;
            // Without visual support, vm is the unrefined PnP increment. It supplies
            // only the scan seed; register_scan still receives use_xy=false.
            fit = try_scan(attempt, expected.compose(ext), v.observed ? "visual" : "metric_pnp", v.observed);
        }
        if (gap_tilt_retry && !fit.accepted && scan_dt > long_scan_gap_s && registered[i - 1]) {
            // Preserve the predicted body origin and relative heading. Drop only
            // the extrapolated roll/pitch increment for this independent ICP seed.
            const Pose predicted_body = prediction.compose(ext.inverse());
            const auto forward = prev_body.rotation().between(predicted_body.rotation()).matrix().col(0).eval();
            if (forward.head<2>().squaredNorm() > 1e-8) {
                const auto rotation = prev_body.rotation().compose(gtsam::Rot3::Rz(std::atan2(forward.y(),forward.x())));
                const Pose seed_scan = Pose(rotation,predicted_body.translation()).compose(ext);
                if (!seed_scan.rotation().equals(prediction.rotation(),1e-8)) {
                    fit = try_scan(++attempt, seed_scan, "previous_tilt", false);
                    if (gap_tilt_height_fit && !v.observed && fit.reason == "oversize_step")
                        fit = try_scan(++attempt, seed_scan, "previous_tilt_height_fit", false, true);
                }
            }
        }
        const Pose scan = fit.accepted ? fit.pose : prediction;
        const Pose increment = previous_scan.between(scan);
        if (fit.accepted) {
            last_scan_increment = increment;
            last_scan_dt = scan_dt;
        } else
            scan_history.clear();
        if (i == 1) {
            const Pose body_at_image0 =
                previous_scan.compose(scale_motion(increment, (a.camera_us - a.lidar_us) * 1e-6 / scan_dt))
                    .compose(ext.inverse());
            world_from_scan_anchor = body_at_image0.inverse();
        }
        image[i] = world_from_scan_anchor.compose(scan)
                       .compose(scale_motion(increment, -offset / scan_dt))
                       .compose(ext.inverse());
        scan_history.add(i, std::move(src), scan);
        previous_scan = scan;
        registered[i] = fit.accepted;
        status << i << ',' << (fit.accepted ? "registered" : "unavailable") << ',' << front.initialized[i]
               << '\n';
        stats << i << ',' << std::max(0, i - 4) << ',' << front.initialized[i] << ','
              << front.pnp_stats[i].used_history << ',' << v.forward << ',' << v.backward << ',' << v.observed
              << ',' << v.refined << ',' << v.reason << ',' << vcount << ',' << scount << ',' << attempt << ','
              << fit.reason << ',' << fit.pairs << ',' << fit.ratio << ',' << fit.rmse << '\n';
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
    const int count = std::count(registered.begin(), registered.end(), true);
    YAML::Node summary;
    summary["requested_frames"] = n;
    summary["processed_windows"] = n - 1;
    summary["exported_frames"] = count;
    summary["unavailable_windows"] = n - count;
    summary["visual_xy_frames"] = xy_count;
    summary["visual_plane_refined_frames"] = refined;
    summary["coverage_rule"] = "anchor plus accepted scan registrations; pure predictions omitted";
    auto file = log_file(out / "summary.yaml");
    file << summary << '\n';
    return count == n ? 0 : 3;
}
} // namespace tracking
