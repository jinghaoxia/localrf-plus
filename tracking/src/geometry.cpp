/**
 * @file geometry.cpp
 * @author jinghao
 * @brief
 * @date 2026-11-22
 * @copyright Copyright (c) 2026
 *
 */
#include "tracking/core.hpp"
#include <algorithm>
#include <Eigen/LU>
#include <cmath>
#include <stdexcept>

namespace tracking {
Eigen::Matrix3d skew(const Eigen::Vector3d& p) {
    Eigen::Matrix3d m;
    m << 0., -p.z(), p.y(), p.z(), 0., -p.x(), -p.y(), p.x(), 0.;
    return m;
}
std::optional<TimeSupport> time_support(const std::vector<Pair>& pairs,
    std::int64_t stamp, int begin, int end, const Options& options) {
    if (begin < 0 || end > static_cast<int>(pairs.size()) || end - begin < 2)
        return std::nullopt;
    auto first = pairs.begin() + begin, last = pairs.begin() + end;
    auto it = std::lower_bound(first, last, stamp,
        [](const Pair& pair, std::int64_t value) { return pair.camera_us < value; });
    if (it != last && it->camera_us == stamp) {
        int i = static_cast<int>(it - pairs.begin());
        return TimeSupport{i, i, 0., false};
    }
    int a, b; bool extrapolated = false;
    if (it == first) {
        if (begin != 0 || !options.allow_start_extrapolation) return std::nullopt;
        a = 0; b = 1; extrapolated = true;
    } else if (it == last) {
        // A requested prefix is never assumed to be the physical sequence end.
        return std::nullopt;
    } else { b = static_cast<int>(it - pairs.begin()); a = b - 1; }
    const double dt = (pairs[b].camera_us - pairs[a].camera_us) * 1e-6;
    if (dt <= 0. || dt > options.max_time_gap) return std::nullopt;
    const double offset = (stamp - pairs[a].camera_us) * 1e-6;
    if (extrapolated && (-offset > options.max_extrapolation || -offset > .5 * dt))
        return std::nullopt;
    return TimeSupport{a, b, offset / dt, extrapolated};
}
Pose timed_pose(const std::vector<Pose>& poses, const TimeSupport& s) {
    if (s.a < 0 || s.b < 0 || s.a >= static_cast<int>(poses.size()) ||
        s.b >= static_cast<int>(poses.size()) || !std::isfinite(s.alpha))
        throw std::invalid_argument("invalid time support");
    if (s.a == s.b) return poses.at(s.a);
    return poses.at(s.a).compose(Pose::Expmap(s.alpha * Pose::Logmap(poses.at(s.a).between(poses.at(s.b)))));
}
Eigen::Vector2d project(const Eigen::Vector3d& p, const Eigen::Matrix3d& K) {
    if (!p.allFinite() || p.z() <= 1e-6) throw std::domain_error("invalid camera projection");
    const Eigen::Vector3d q = K * p;
    Eigen::Vector2d pixel = q.head<2>() / q.z();
    if (!pixel.allFinite()) throw std::domain_error("nonfinite camera projection");
    return pixel;
}
std::optional<Eigen::Vector3d> ray_sphere_point(const Pose& camera,
    const Eigen::Vector2d& pixel, const Eigen::Matrix3d& K,
    const Eigen::Vector3d& center, double range) {
    if (!pixel.allFinite() || !center.allFinite() || !std::isfinite(range) || range <= 0.)
        return std::nullopt;
    Eigen::Vector3d ray = K.inverse() * Eigen::Vector3d(pixel.x(), pixel.y(), 1.);
    ray = camera.rotation().matrix() * ray.normalized();
    Eigen::Vector3d offset = camera.translation() - center;
    double dot = ray.dot(offset), discriminant = dot * dot - offset.squaredNorm() + range * range;
    if (!std::isfinite(discriminant) || discriminant < 0.) return std::nullopt;
    double a = -dot - std::sqrt(discriminant), b = -dot + std::sqrt(discriminant);
    if (a > 1e-6 || b <= 1e-6) return std::nullopt; // Ambiguous two-front-root cases are rejected.
    return Eigen::Vector3d(camera.translation() + b * ray);
}
} // namespace tracking
