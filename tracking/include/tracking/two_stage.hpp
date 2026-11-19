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
// The shared frontend has already produced the cached PnP seeds and LK tracks.
int run_two_stage(const Dataset &, const Frontend &, const std::filesystem::path &out,
                  bool visual_yaw = false, bool gap_pnp_retry = false, bool gap_tilt_retry = false,
                  bool gap_tilt_height_fit = false);
} // namespace tracking
