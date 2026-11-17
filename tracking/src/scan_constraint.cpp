#include "tracking/core.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace tracking {
namespace {
// These are validation settings, not calibrated sensor uncertainties. In
// particular the point-to-point optimizer's Hessian is NEVER exported.
constexpr std::size_t kMaximumPoints = 384;
constexpr std::size_t kMinimumPairs = 24;
constexpr double kCorrespondenceDistance = .6;
constexpr double kVoxelSize = .12;
constexpr double kProfileTrimFraction = .8;
constexpr double kEffectiveBlocks = 24.;
using Cloud = std::vector<RawPoint>;
using Cell = std::tuple<long long, long long, long long>;

Vec6 scale_vector(const Options& options) {
    Vec6 scale;
    scale.head<3>().setConstant(options.rotation_scale);
    scale.tail<3>().setConstant(options.translation_scale);
    return scale;
}

std::uint64_t cell_hash(const Cell& cell) {
    const auto mix = [](std::uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    return mix(static_cast<std::uint64_t>(std::get<0>(cell))) ^
           mix(static_cast<std::uint64_t>(std::get<1>(cell)) + 0x9e3779b97f4a7c15ULL) ^
           mix(static_cast<std::uint64_t>(std::get<2>(cell)) + 0x632be59bd9b4e019ULL);
}

Cloud select_pool(const Cloud& input, std::size_t residue) {
    std::map<Cell, RawPoint> cells;
    std::set<std::size_t> ids;
    for (const auto& point : input) {
        if (point.id % 4 != residue || !point.xyz.allFinite()) continue;
        if (!ids.insert(point.id).second) throw std::invalid_argument("duplicate scan raw ID");
        const double range = point.xyz.norm();
        if (range < .5 || range > 30.) continue;
        Cell cell{static_cast<long long>(std::floor(point.xyz.x() / kVoxelSize)),
                  static_cast<long long>(std::floor(point.xyz.y() / kVoxelSize)),
                  static_cast<long long>(std::floor(point.xyz.z() / kVoxelSize))};
        auto found = cells.find(cell);
        if (found == cells.end() || point.id < found->second.id) cells[cell] = point;
    }
    std::vector<std::pair<Cell, RawPoint>> ordered(cells.begin(), cells.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        const auto ha = cell_hash(a.first), hb = cell_hash(b.first);
        return ha == hb ? a.first < b.first : ha < hb;
    });
    Cloud result;
    for (std::size_t i = 0; i < std::min(kMaximumPoints, ordered.size()); ++i)
        result.push_back(ordered[i].second);
    return result;
}

std::pair<std::size_t, double> closest(const Cloud& cloud, const Eigen::Vector3d& point) {
    std::size_t index = 0;
    double distance = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < cloud.size(); ++i) {
        const double d = (point - cloud[i].xyz).squaredNorm();
        if (d < distance) { distance = d; index = i; }
    }
    return {index, distance};
}

Cloud transformed(const Cloud& cloud, const Pose& pose) {
    Cloud result;
    result.reserve(cloud.size());
    for (const auto& point : cloud) result.push_back({point.id, pose.transformFrom(point.xyz)});
    return result;
}

struct Pairing { std::size_t first = 0, second = 0; double squared_distance = 0.; };
std::vector<Pairing> correspondences(const Cloud& first, const Cloud& second, const Pose& pose) {
    if (first.empty() || second.empty()) return {};
    const Cloud moved = transformed(second, pose);
    std::vector<std::size_t> reverse(first.size());
    for (std::size_t i = 0; i < first.size(); ++i) reverse[i] = closest(moved, first[i].xyz).first;
    std::vector<Pairing> result;
    for (std::size_t j = 0; j < moved.size(); ++j) {
        const auto match = closest(first, moved[j].xyz);
        if (reverse[match.first] == j && match.second < kCorrespondenceDistance * kCorrespondenceDistance)
            result.push_back({match.first, j, match.second});
    }
    return result;
}

// Profile objective: re-associate for EVERY evaluation, including all mixed
// finite differences. Equal source/target directions reduce sampling asymmetry.
// Trimming is a declared robust point-set objective, not a covariance formula.
double profile_cost(const Cloud& first, const Cloud& second, const Pose& pose, double sigma) {
    if (first.empty() || second.empty()) return std::numeric_limits<double>::infinity();
    const Cloud moved = transformed(second, pose);
    const auto directed = [](const Cloud& reference, const Cloud& query) {
        std::vector<double> distances;
        std::size_t supported = 0;
        for (const auto& point : query) {
            const double distance = closest(reference, point.xyz).second;
            if (distance < kCorrespondenceDistance * kCorrespondenceDistance) ++supported;
            distances.push_back(std::min(distance, kCorrespondenceDistance * kCorrespondenceDistance));
        }
        if (supported < kMinimumPairs || supported < .65 * query.size())
            return std::numeric_limits<double>::infinity();
        std::sort(distances.begin(), distances.end());
        const std::size_t count = std::max<std::size_t>(1, std::floor(kProfileTrimFraction * distances.size()));
        return std::accumulate(distances.begin(), distances.begin() + count, 0.) / count;
    };
    const double a = directed(first, moved), b = directed(moved, first);
    return .25 * kEffectiveBlocks * (a + b) / (sigma * sigma);
}

struct Registration { Pose pose; std::size_t pairs = 0; double cost = 0.; bool valid = false; };
Registration register_points(const Cloud& first, const Cloud& second, const Pose& initial,
                             const Options& options) {
    Registration result{initial, 0, 0., false};
    const Vec6 scale = scale_vector(options);
    const double sigma = std::max(.03, options.range_floor);
    double current = profile_cost(first, second, result.pose, sigma);
    if (!std::isfinite(current)) return result;
    for (int iteration = 0; iteration < 25; ++iteration) {
        const auto pairs = correspondences(first, second, result.pose);
        if (pairs.size() < kMinimumPairs) return result;
        result.pairs = pairs.size(); result.valid = true;
        Mat6 H = Mat6::Zero(); Vec6 gradient = Vec6::Zero();
        const Eigen::Matrix3d R = result.pose.rotation().matrix();
        for (const auto& pair : pairs) {
            const auto& source = second[pair.second].xyz;
            const Eigen::Vector3d residual = result.pose.transformFrom(source) - first[pair.first].xyz;
            Eigen::Matrix<double, 3, 6> J;
            J.leftCols<3>() = -R * skew(source); J.rightCols<3>() = R;
            J *= scale.asDiagonal();
            const double weight = std::min(1., sigma / std::max(sigma, residual.norm()));
            H.noalias() += weight * J.transpose() * J;
            gradient.noalias() += weight * J.transpose() * residual;
        }
        // Numerical regularization here is only for finding a local mean.
        H.diagonal().array() += std::max(1e-12, H.trace() * 1e-8);
        Vec6 step = -H.ldlt().solve(gradient);
        if (!step.allFinite()) { result.valid = false; break; }
        if (step.norm() > 4.) step *= 4. / step.norm();
        bool accepted = false;
        for (int retry = 0; retry < 8; ++retry) {
            const Pose candidate = result.pose.compose(Pose::Expmap(scale.cwiseProduct(step)));
            const double cost = profile_cost(first, second, candidate, sigma);
            if (std::isfinite(cost) && cost <= current + 1e-12) {
                result.pose = candidate; current = cost; accepted = true; break;
            }
            step *= .5;
        }
        if (!accepted || step.norm() < 1e-5) break;
    }
    result.cost = current;
    return result;
}

// A one-dimensional sampling neighbourhood cannot establish a surface normal.
// This only vetoes insufficient sampling; its eigenvectors are never factors.
bool spatial_support(const Cloud& cloud) {
    if (cloud.size() < 2 * kMinimumPairs) return false;
    std::size_t tested = 0, spread = 0;
    for (std::size_t i = 0; i < cloud.size(); i += std::max<std::size_t>(1, cloud.size() / 48)) {
        std::vector<std::pair<double, std::size_t>> neighbors;
        for (std::size_t j = 0; j < cloud.size(); ++j)
            neighbors.emplace_back((cloud[i].xyz - cloud[j].xyz).squaredNorm(), j);
        const std::size_t count = std::min<std::size_t>(12, neighbors.size());
        std::partial_sort(neighbors.begin(), neighbors.begin() + count, neighbors.end());
        Eigen::Vector3d center = Eigen::Vector3d::Zero();
        for (std::size_t k = 0; k < count; ++k) center += cloud[neighbors[k].second].xyz;
        center /= count;
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (std::size_t k = 0; k < count; ++k) {
            const Eigen::Vector3d delta = cloud[neighbors[k].second].xyz - center;
            covariance.noalias() += delta * delta.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(covariance, Eigen::EigenvaluesOnly);
        if (eig.info() != Eigen::Success) continue;
        ++tested;
        if (eig.eigenvalues()[2] > 1e-8 && eig.eigenvalues()[1] > .05 * eig.eigenvalues()[2]) ++spread;
    }
    return tested >= 12 && spread >= .6 * tested;
}

Mat6 profile_hessian(const Cloud& first, const Cloud& second, const Pose& pose,
                     const Options& options, double radius) {
    const Vec6 scale = scale_vector(options);
    const auto f = [&](const Vec6& q) {
        return profile_cost(first, second, pose.compose(Pose::Expmap(scale.cwiseProduct(q))),
                            std::max(.03, options.range_floor));
    };
    const double zero = f(Vec6::Zero());
    Mat6 H = Mat6::Zero();
    for (int i = 0; i < 6; ++i) {
        Vec6 a = Vec6::Zero(); a[i] = radius;
        H(i,i) = (f(a) + f(-a) - 2. * zero) / (radius * radius);
        for (int j = 0; j < i; ++j) {
            Vec6 b = Vec6::Zero(); b[j] = radius;
            H(i,j) = H(j,i) = (f(a+b) - f(a-b) - f(-a+b) + f(-a-b)) / (4. * radius * radius);
        }
    }
    return H;
}

unsigned block(const Eigen::Vector3d& p) {
    Cell cell{static_cast<long long>(std::floor(p.x() / .75)),
              static_cast<long long>(std::floor(p.y() / .75)),
              static_cast<long long>(std::floor(p.z() / .75))};
    return static_cast<unsigned>(cell_hash(cell) % 4);
}

Cloud without_block(const Cloud& input, unsigned excluded, const Pose& common_from_input) {
    Cloud output;
    for (const auto& point : input)
        if (block(common_from_input.transformFrom(point.xyz)) != excluded) output.push_back(point);
    return output;
}
} // namespace

ScanConstraint scan_constraint(const std::vector<RawPoint>& first,
    const std::vector<RawPoint>& second, const Pose& initial, const Options& options) {
    if (!(options.rotation_scale > 0.) || !(options.translation_scale > 0.) || !(options.range_floor > 0.))
        throw std::invalid_argument("positive scan scales and range floor required");
    ScanConstraint result;
    result.measurement = initial;
    result.reason = "insufficient_scan_support";
    const Cloud target = select_pool(first, 3), source = select_pool(second, 1);
    for (const auto& p : target) result.first_ids.push_back(p.id);
    for (const auto& p : source) result.second_ids.push_back(p.id);
    if (target.size() < 2*kMinimumPairs || source.size() < 2*kMinimumPairs) return result;
    if (!spatial_support(target) || !spatial_support(source)) {
        result.reason = "line_or_strip_sampling_unsupported"; return result;
    }
    const auto registration = register_points(target, source, initial, options);
    result.measurement = registration.pose; result.pairs = registration.pairs; result.cost = registration.cost;
    if (!registration.valid) { result.reason = "registration_no_overlap"; return result; }
    std::array<Mat6, 3> profiles;
    const std::array<double, 3> radii{1., 2., 3.5};
    for (std::size_t k = 0; k < profiles.size(); ++k) {
        profiles[k] = profile_hessian(target, source, result.measurement, options, radii[k]);
        if (!profiles[k].allFinite()) { result.reason = "profile_outside_overlap"; return result; }
    }
    const Mat6 average = (profiles[0] + profiles[1] + profiles[2]) / 3.;
    Eigen::SelfAdjointEigenSolver<Mat6> eig(average);
    if (eig.info() != Eigen::Success) { result.reason = "profile_eigendecomposition_failed"; return result; }
    result.eigenvalues = eig.eigenvalues();
    const Vec6 scale = scale_vector(options);
    std::array<Vec6, 4> block_changes;
    std::array<Mat6, 4> block_profiles;
    for (unsigned group = 0; group < 4; ++group) {
        const auto a = without_block(target, group, Pose());
        const auto b = without_block(source, group, result.measurement);
        if (a.size() + 8 > target.size() || b.size() + 8 > source.size()) {
            result.reason = "insufficient_independent_spatial_blocks"; return result;
        }
        const auto subset = register_points(a, b, result.measurement, options);
        if (!subset.valid) { result.reason = "block_registration_failed"; return result; }
        block_changes[group] = Pose::Logmap(result.measurement.between(subset.pose)).cwiseQuotient(scale);
        // Use the same tangent origin as the complete profile. Comparing each
        // subset's own eigenvectors would hide a shifted mean or changed axis.
        block_profiles[group] = profile_hessian(a, b, result.measurement, options, 2.);
        if (!block_profiles[group].allFinite()) {
            result.reason = "block_profile_outside_overlap"; return result;
        }
    }
    std::vector<Vec6> directions;
    std::vector<double> weights;
    result.profile_consistency = 1.; result.block_consistency = 0.;
    const double maximum = std::max(0., eig.eigenvalues().maxCoeff());
    for (int k = 0; k < 6; ++k) {
        if (eig.eigenvalues()[k] <= std::max(.05, .08 * maximum)) continue;
        const Vec6 direction = eig.eigenvectors().col(k);
        double smallest = std::numeric_limits<double>::infinity(), largest = 0.;
        for (const auto& H : profiles) {
            const double curvature = direction.dot(H * direction);
            smallest = std::min(smallest, curvature); largest = std::max(largest, curvature);
        }
        if (!(smallest > .05) || smallest < .45 * largest) continue;
        bool stable_direction = true;
        for (const auto& H : block_profiles) {
            const double curvature = direction.dot(H * direction);
            Eigen::SelfAdjointEigenSolver<Mat6> subset_eig(H);
            if (subset_eig.info() != Eigen::Success || curvature < .5 * smallest || curvature > 2. * largest) {
                stable_direction = false; break;
            }
            double weak_projection = 0.;
            const double threshold = std::max(.05, .08*subset_eig.eigenvalues().maxCoeff());
            for (int j=0; j<6; ++j)
                if (subset_eig.eigenvalues()[j] <= threshold)
                    weak_projection += std::pow(direction.dot(subset_eig.eigenvectors().col(j)), 2);
            if (weak_projection > .1) { stable_direction = false; break; }
        }
        if (!stable_direction) continue;
        double instability = 0., variance = 0.;
        for (const auto& change : block_changes) {
            const double v = direction.dot(change);
            instability = std::max(instability, std::abs(v)); variance += v*v / block_changes.size();
        }
        if (instability > .5) continue;
        // A second low-cost basin after re-registration indicates an ambiguous
        // displacement, even when a local finite-difference curvature is large.
        bool recovered = true;
        for (const double sign : {-1., 1.}) {
            const Pose perturbed = result.measurement.compose(Pose::Expmap(scale.cwiseProduct(sign*4.*direction)));
            const auto again = register_points(target, source, perturbed, options);
            if (!again.valid) { recovered = false; break; }
            const Vec6 change = Pose::Logmap(result.measurement.between(again.pose)).cwiseQuotient(scale);
            if (std::abs(direction.dot(change)) > .5) { recovered = false; break; }
        }
        if (!recovered) continue;
        directions.push_back(direction);
        // Cap by held-out dispersion plus an explicit uncalibrated floor. This
        // does not turn the conditional curvature into a calibrated covariance.
        weights.push_back(std::min(smallest, 1. / (.25 + variance)));
        result.profile_consistency = std::min(result.profile_consistency, smallest / largest);
        result.block_consistency = std::max(result.block_consistency, instability);
    }
    result.sqrt_information.resize(directions.size(), 6);
    for (std::size_t i = 0; i < directions.size(); ++i)
        result.sqrt_information.row(i) = std::sqrt(weights[i]) * directions[i].cwiseQuotient(scale).transpose();
    if (directions.empty()) {
        result.profile_consistency = 0.; result.reason = "no_stable_scan_direction";
    } else {
        result.reason = "supported_partial_scan_motion";
    }
    return result;
}

bool scan_domain_valid(const ScanConstraint& constraint, const std::vector<Pose>& poses,
    const Calibration& calibration, const std::vector<Packet>& packets, const Options& options) {
    if (constraint.sqrt_information.rows() == 0) return true;
    if (constraint.first < 0 || constraint.second < 0 ||
        static_cast<std::size_t>(constraint.first) >= packets.size() ||
        static_cast<std::size_t>(constraint.second) >= packets.size()) return false;
    try {
        const Pose a = timed_pose(poses, constraint.first_support).compose(calibration.body_lidar);
        const Pose b = timed_pose(poses, constraint.second_support).compose(calibration.body_lidar);
        const Pose relative = a.between(b);
        const Vec6 delta = Pose::Logmap(constraint.measurement.between(relative)).cwiseQuotient(scale_vector(options));
        if (!delta.allFinite() || delta.norm() > 6.) return false;
        const Cloud first = select_pool(packets[constraint.first].points, 3);
        const Cloud second = select_pool(packets[constraint.second].points, 1);
        const double cost = profile_cost(first, second, relative, std::max(.03, options.range_floor));
        return std::isfinite(cost) && cost <= constraint.cost + std::max(4., .5 * constraint.cost);
    } catch (const std::exception&) { return false; }
}
} // namespace tracking
