#include "tracking/core.hpp"
#include <iostream>
#include <stdexcept>

using namespace tracking;
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
Linearization block(const Eigen::MatrixXd& pose_j, const Eigen::MatrixXd& point_j,
                    const Eigen::VectorXd& residual) {
    Linearization linear;
    linear.H = pose_j.transpose() * pose_j;
    linear.g = pose_j.transpose() * residual;
    PointBlock point;
    point.H = point_j.transpose() * point_j;
    point.g = point_j.transpose() * residual;
    point.cross = pose_j.transpose() * point_j;
    point.pose_jacobian = pose_j;
    point.point_jacobian = point_j;
    point.residual = residual;
    linear.points.push_back(point);
    return linear;
}
void tiny_nuisance_does_not_become_a_prior() {
    Eigen::MatrixXd pose_j = Eigen::MatrixXd::Zero(3, 6);
    pose_j(0, 3) = 1.;
    Eigen::Matrix3d point_j = Eigen::Matrix3d::Identity();
    point_j(0, 0) = 1e-6;
    Eigen::Vector3d residual(2., 1., -1.);
    auto reduced = schur(block(pose_j, point_j, residual));
    // The old H_pp cutoff dropped its 1e-12 mode and returned H(3,3)=1.
    require(reduced.H.norm() < 1e-20, "tiny nonzero nuisance must eliminate all conditional pose information");
    require(reduced.g.norm() < 1e-20, "nuisance must be eliminated from the gradient too");
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(6); dx[3] = .4;
    const Eigen::Vector3d dp = reduced.point_step_constant[0] + reduced.point_step_pose[0] * dx;
    require((residual + pose_j * dx + point_j * dp).norm() < 1e-10,
            "square-root back substitution must solve tiny nuisance modes");
}
void near_parallel_columns_preserve_only_independent_rows() {
    Eigen::MatrixXd point_j = Eigen::MatrixXd::Zero(4, 3);
    point_j(0, 0) = 1.; point_j(0, 1) = 1.; point_j(1, 1) = 1e-7; point_j(2, 2) = 1.;
    Eigen::MatrixXd pose_j = Eigen::MatrixXd::Zero(4, 6);
    pose_j(1, 3) = 1.; pose_j(3, 3) = 2.;
    Eigen::Vector4d residual(2., 3., 4., 5.);
    auto reduced = schur(block(pose_j, point_j, residual));
    Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(6, 6); expected(3, 3) = 4.;
    Eigen::VectorXd expected_g = Eigen::VectorXd::Zero(6); expected_g[3] = 10.;
    require((reduced.H - expected).norm() < 1e-10, "near-dependent nuisance must not retain conditional pose rows");
    require((reduced.g - expected_g).norm() < 1e-10, "near-dependent nuisance gradient elimination");
    // Exact rank deficiency leaves a genuine independent observation intact.
    point_j.col(1).setZero();
    reduced = schur(block(pose_j, point_j, residual));
    require(std::abs(reduced.H(3, 3) - 5.) < 1e-10, "true null nuisance must not erase independent pose information");
}
void low_parallax_monocular_scale_remains_free() {
    Options options; options.use_ranges = false; options.huber = 1e8;
    for (const double baseline : {1e-3, 1e-5, 1e-7}) {
        Graph graph; graph.begin = 0; graph.end = 3;
        graph.calibration.K << 400., 0., 320., 0., 390., 200., 0., 0., 1.;
        for (int frame = 0; frame < 3; ++frame)
            graph.poses.emplace_back(gtsam::Rot3(), Eigen::Vector3d(frame * baseline, 0., 0.));
        for (int index = 0; index < 24; ++index) {
            Landmark point; point.id = index;
            point.point = Eigen::Vector3d(-1. + .21 * (index % 9), -.5 + .2 * (index % 6), 4. + .3 * (index % 7));
            for (int frame = 0; frame < 3; ++frame)
                point.pixels.push_back({frame, project(graph.poses[frame].transformTo(point.point), graph.calibration.K)});
            graph.landmarks.push_back(point);
        }
        const auto linear = linearize(graph, options);
        const auto reduced = schur(linear);
        Eigen::VectorXd scale_mode = Eigen::VectorXd::Zero(12);
        scale_mode[3] = 1.; scale_mode[9] = 2.; scale_mode.normalize();
        const double relative_error = (reduced.H * scale_mode).norm() / std::max(1., reduced.H.norm());
        require(relative_error < 1e-8, "low-parallax monocular scale gained artificial information");
        require(reduced.g.norm() < 1e-10, "zero residual must give zero reduced gradient");
        for (std::size_t index = 0; index < graph.landmarks.size(); ++index) {
            const Eigen::Vector3d dp = reduced.point_step_pose[index] * scale_mode;
            const auto& point = linear.points[index];
            const double residual_error = (point.pose_jacobian * scale_mode + point.point_jacobian * dp).norm();
            require(residual_error < 1e-5, "low-parallax scale back substitution must remain a residual null mode");
        }
    }
}
}
int main() {
    try {
        tiny_nuisance_does_not_become_a_prior();
        near_parallel_columns_preserve_only_independent_rows();
        low_parallax_monocular_scale_remains_free();
        std::cout << "square-root nuisance elimination and low-parallax scale tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Schur test: " << error.what() << '\n'; return 1;
    }
}
