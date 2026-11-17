#include "tracking/core.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace tracking {
namespace {
using Jacobians = std::map<int, Eigen::MatrixXd>;
int offset(const Graph& graph, int frame) {
    if (frame < graph.begin || frame >= graph.end) throw std::invalid_argument("factor outside active window");
    return frame == graph.begin ? -1 : 6 * (frame - graph.begin - 1);
}
void add(Linearization& out, const Graph& graph, const Options& options,
    Eigen::VectorXd residual, Jacobians jacobians, int point, Eigen::MatrixXd jp) {
    if (!residual.allFinite()) throw std::domain_error("nonfinite factor");
    const double norm = residual.norm(), k = options.huber;
    out.cost += norm <= k ? .5 * norm * norm : k * (norm - .5 * k);
    const double weight = norm <= k || norm == 0. ? 1. : std::sqrt(k / norm);
    residual *= weight;
    for (auto& item : jacobians) item.second *= weight;
    if (point >= 0 && jp.size()) jp *= weight;
    if (point >= 0 && jp.size()) {
        auto& block = out.points.at(point);
        const int first = block.residual.size(), count = residual.size();
        block.pose_jacobian.conservativeResize(first + count, out.H.rows());
        block.pose_jacobian.bottomRows(count).setZero();
        block.point_jacobian.conservativeResize(first + count, 3);
        block.point_jacobian.bottomRows(count) = jp;
        block.residual.conservativeResize(first + count);
        block.residual.tail(count) = residual;
        for (const auto& item : jacobians) {
            const int column = offset(graph, item.first);
            if (column >= 0) block.pose_jacobian.block(first, column, count, 6) = item.second;
        }
    }
    for (const auto& a : jacobians) {
        const int ai = offset(graph, a.first); if (ai < 0) continue;
        out.g.segment<6>(ai).noalias() += a.second.transpose() * residual;
        for (const auto& b : jacobians) {
            const int bi = offset(graph, b.first); if (bi < 0) continue;
            out.H.block<6,6>(ai, bi).noalias() += a.second.transpose() * b.second;
        }
        if (point >= 0 && jp.size())
            out.points.at(point).cross.block(ai, 0, 6, 3).noalias() += a.second.transpose() * jp;
    }
    if (point >= 0 && jp.size()) {
        out.points.at(point).H.noalias() += jp.transpose() * jp;
        out.points.at(point).g.noalias() += jp.transpose() * residual;
    }
}
Jacobians numerical_pose(const Graph& graph, const std::set<int>& keys,
    const std::function<Eigen::VectorXd(const std::vector<Pose>&)>& function) {
    Jacobians result;
    constexpr double eps = 1e-6;
    auto poses = graph.poses;
    const int rows = function(poses).size();
    for (int key : keys) {
        if (offset(graph, key) < 0) continue;
        Eigen::MatrixXd j(rows, 6);
        for (int d = 0; d < 6; ++d) {
            Vec6 step = Vec6::Zero(); step[d] = eps;
            poses[key] = graph.poses[key].compose(Pose::Expmap(step));
            const Eigen::VectorXd plus = function(poses);
            poses[key] = graph.poses[key].compose(Pose::Expmap(-step));
            j.col(d) = (plus - function(poses)) / (2. * eps);
        }
        poses[key] = graph.poses[key]; result.emplace(key, j);
    }
    return result;
}
}
Linearization linearize(const Graph& graph, const Options& options,
    bool include_ranges, bool include_scans, bool derivatives) {
    const int n = 6 * (graph.end - graph.begin - 1);
    if (n <= 0) throw std::invalid_argument("graph needs two poses");
    Linearization out;
    out.H = Eigen::MatrixXd::Zero(n,n); out.g = Eigen::VectorXd::Zero(n);
    out.points.resize(graph.landmarks.size());
    for (auto& point : out.points) point.cross = Eigen::MatrixXd::Zero(n,3);
    for (std::size_t index = 0; index < graph.landmarks.size(); ++index) {
        const auto& landmark = graph.landmarks[index];
        for (const auto& obs : landmark.pixels) {
            const Pose camera = graph.poses.at(obs.frame).compose(graph.calibration.body_camera);
            const Eigen::Vector3d pc = camera.transformTo(landmark.point);
            const Eigen::Vector2d residual = (project(pc, graph.calibration.K) - obs.uv) / options.pixel_sigma;
            Jacobians j; Eigen::MatrixXd jp;
            if (derivatives) {
                Eigen::Matrix<double,2,3> projection;
                const auto& K = graph.calibration.K;
                projection << K(0,0)/pc.z(), K(0,1)/pc.z(), -(K(0,0)*pc.x()+K(0,1)*pc.y())/(pc.z()*pc.z()),
                              K(1,0)/pc.z(), K(1,1)/pc.z(), -(K(1,0)*pc.x()+K(1,1)*pc.y())/(pc.z()*pc.z());
                projection /= options.pixel_sigma;
                Eigen::Matrix<double,3,6> point_camera;
                point_camera << skew(pc), -Eigen::Matrix3d::Identity();
                j.emplace(obs.frame, projection * point_camera * graph.calibration.body_camera.inverse().AdjointMap());
                jp = projection * camera.rotation().matrix().transpose();
            }
            add(out, graph, options, residual, j, index, jp); ++out.pixels;
        }
        if (options.use_ranges && include_ranges && landmark.range) {
            const auto& obs = *landmark.range;
            const auto residual = [&](const std::vector<Pose>& poses) -> Eigen::VectorXd {
                const Pose lidar = timed_pose(poses, obs.support).compose(graph.calibration.body_lidar);
                Eigen::VectorXd r(1); r[0] = (lidar.transformTo(landmark.point).norm() - obs.range) / obs.sigma;
                return r;
            };
            Jacobians j; Eigen::MatrixXd jp;
            if (derivatives) {
                j = numerical_pose(graph, {obs.support.a, obs.support.b}, residual);
                const auto center = timed_pose(graph.poses, obs.support).compose(graph.calibration.body_lidar).translation();
                Eigen::Vector3d direction = landmark.point - center;
                if (direction.norm() < 1e-8) throw std::domain_error("landmark at lidar center");
                jp = direction.normalized().transpose() / obs.sigma;
            }
            add(out, graph, options, residual(graph.poses), j, index, jp); ++out.ranges;
        }
    }
    if (options.use_scans && include_scans) for (const auto& obs : graph.scans) {
        if (!obs.sqrt_information.rows()) continue;
        const auto residual = [&](const std::vector<Pose>& poses) -> Eigen::VectorXd {
            const Pose a = timed_pose(poses, obs.first_support).compose(graph.calibration.body_lidar);
            const Pose b = timed_pose(poses, obs.second_support).compose(graph.calibration.body_lidar);
            return obs.sqrt_information * Pose::Logmap(obs.measurement.inverse().compose(a.between(b)));
        };
        Jacobians j;
        if (derivatives) j = numerical_pose(graph,
            {obs.first_support.a, obs.first_support.b, obs.second_support.a, obs.second_support.b}, residual);
        add(out, graph, options, residual(graph.poses), j, -1, Eigen::MatrixXd());
        out.scan_rows += obs.sqrt_information.rows();
    }
    if (!out.H.allFinite() || !out.g.allFinite() || !std::isfinite(out.cost))
        throw std::domain_error("nonfinite linearization");
    return out;
}
Reduced schur(const Linearization& in) {
    Reduced out;
    out.H = in.H; out.g = in.g;
    for (const auto& p : in.points) {
        if (p.residual.size() == 0) {
            out.point_step_constant.push_back(Eigen::Vector3d::Zero());
            out.point_step_pose.push_back(Eigen::MatrixXd::Zero(3, in.H.rows()));
            continue;
        }
        if (p.point_jacobian.rows() != p.residual.size() || p.point_jacobian.cols() != 3 ||
            p.pose_jacobian.rows() != p.residual.size() || p.pose_jacobian.cols() != in.H.rows())
            throw std::invalid_argument("inconsistent landmark Jacobian rows");
        // Normalize columns before SVD: a weak depth derivative must still be
        // eliminated, rather than silently freezing depth through an H_pp cutoff.
        Eigen::Vector3d inverse_norm;
        for (int k = 0; k < 3; ++k) {
            const double norm = p.point_jacobian.col(k).norm();
            inverse_norm[k] = norm > 0. ? 1. / norm : 1.;
        }
        const Eigen::MatrixXd normalized = p.point_jacobian * inverse_norm.asDiagonal();
        if (!normalized.allFinite()) throw std::domain_error("nonfinite landmark Jacobian");
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(normalized, Eigen::ComputeThinU | Eigen::ComputeThinV);
        if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
            throw std::runtime_error("landmark Jacobian SVD failed");
        const double cutoff = std::numeric_limits<double>::epsilon() *
            std::max(normalized.rows(), normalized.cols()) * svd.singularValues()[0];
        int rank = 0;
        while (rank < svd.singularValues().size() && svd.singularValues()[rank] > cutoff) ++rank;
        const Eigen::MatrixXd u = svd.matrixU().leftCols(rank);
        const Eigen::MatrixXd inverse = inverse_norm.asDiagonal() * svd.matrixV().leftCols(rank) *
            svd.singularValues().head(rank).cwiseInverse().asDiagonal() * u.transpose();
        out.point_step_constant.push_back(-inverse * p.residual);
        out.point_step_pose.push_back(-inverse * p.pose_jacobian);
        const Eigen::MatrixXd projected_j = p.pose_jacobian - u * (u.transpose() * p.pose_jacobian);
        const Eigen::VectorXd projected_r = p.residual - u * (u.transpose() * p.residual);
        // Retain scan-only information already in H/g and replace this track's
        // conditional contribution with its residual-space projection.
        out.H.noalias() -= p.pose_jacobian.transpose() * p.pose_jacobian;
        out.H.noalias() += projected_j.transpose() * projected_j;
        out.g.noalias() -= p.pose_jacobian.transpose() * p.residual;
        out.g.noalias() += projected_j.transpose() * projected_r;
    }
    out.H = (.5 * (out.H + out.H.transpose())).eval();
    if (!out.H.allFinite() || !out.g.allFinite()) throw std::domain_error("nonfinite Schur projection");
    return out;
}
} // namespace tracking
