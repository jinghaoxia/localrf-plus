#pragma once
#include "tracking/core.hpp"

namespace tracking {
namespace scan_yaw {
// Dimensionless ratios relative to the mean scan curvature about body X/Y.
inline constexpr double weak_ratio = 1e-3;
inline constexpr double visual_ratio = 1e-2;
// ZYX heading and derivative w.r.t. a left rotation in world coordinates.
bool heading(const gtsam::Rot3 &previous, const gtsam::Rot3 &current,
             double &yaw, Eigen::Vector3d &jacobian);
double conditional_ratio(const Mat6 &scan_h, const Eigen::Vector3d &yaw_jacobian,
                         const gtsam::Rot3 &previous, double &reference);
} // namespace scan_yaw
struct ScanOptions {
    static constexpr int startup_scans = 4; // Includes the frame-zero anchor.
    double map_radius = 25.;
    bool projected = true;
    bool rolling_startup = false;
    bool pnp_heading = true; // Applies only to the weak-yaw factor of the joint solver.
};
int run_two_stage(const Dataset &, Frontend &, const std::filesystem::path &out,
                  const ScanOptions &options = {});
} // namespace tracking
