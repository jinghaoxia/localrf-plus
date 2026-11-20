#pragma once

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <opencv2/core.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tracking {
using Pose = gtsam::Pose3;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
struct Options {
    int window = 5, max_features = 600;
    double association_radius_px = 2., range_floor = .05;
    double max_time_gap = .75, max_extrapolation = .25;
    bool allow_start_extrapolation = true, pnp_window_fallback = false, pnp_guide_car_filter = false;
    unsigned seed = 71;
};
struct Calibration {
    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    Pose body_camera, body_lidar;
    int width = 0, height = 0, image_width = 640, image_height = 0;
    std::int64_t origin_us = 0;
};
struct Pair {
    int index = 0;
    std::int64_t camera_us = 0, lidar_us = 0;
};
struct RawPoint { std::size_t id = 0; Eigen::Vector3d xyz = Eigen::Vector3d::Zero(); };
std::vector<std::size_t> guide_car_returns(const std::vector<RawPoint>&, const Pose& body_lidar);
struct Packet {
    cv::Mat image;
    std::vector<RawPoint> points;
    std::vector<std::size_t> pnp_excluded_ids; // Sorted original PCD record IDs, only for metric association.
};
struct Dataset {
    std::filesystem::path directory;
    Calibration calibration;
    std::vector<Pair> pairs;
    std::size_t full_count = 0;
    std::vector<RawPoint> read_scan(std::size_t frame) const;
    Packet read(std::size_t frame) const;
};
Dataset load_dataset(const std::filesystem::path& directory, std::size_t end);
std::vector<RawPoint> read_pcd(const std::filesystem::path& path);
void write_tum(const std::filesystem::path&, const Dataset&, const std::vector<Pose>&);

struct TimeSupport { int a = 0, b = 0; double alpha = 0.; bool extrapolated = false; };
std::optional<TimeSupport> time_support(const std::vector<Pair>& pairs, std::int64_t stamp,
                                      int begin, int end, const Options& options);
Pose timed_pose(const std::vector<Pose>& poses, const TimeSupport& support);
Eigen::Matrix3d skew(const Eigen::Vector3d& point);
Eigen::Vector2d project(const Eigen::Vector3d& camera_point, const Eigen::Matrix3d& K);
std::optional<Eigen::Vector3d> ray_sphere_point(const Pose& world_camera,
    const Eigen::Vector2d& pixel, const Eigen::Matrix3d& K,
    const Eigen::Vector3d& lidar_center, double range);

struct Pixel { int frame = 0; Eigen::Vector2d uv = Eigen::Vector2d::Zero(); };
struct Track { std::size_t id = 0; std::vector<Pixel> pixels; };
struct RangeObservation {
    int scan = 0, frame = 0;
    std::size_t raw_id = 0;
    Eigen::Vector3d raw_point = Eigen::Vector3d::Zero();
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    TimeSupport support;
    double range = 0., sigma = .05, pixel_distance = 0., spread = 0.;
    int neighbors = 0;
};
struct RangeSelectionStats {
    bool time_supported = false;
    int projected = 0, associated = 0;
};
struct PnpStats {
    RangeSelectionStats direct;
    int tracked = 0, direct_candidates = 0, history_candidates = 0;
    bool used_history = false;
};
// Only pool A (raw_id % 2 == 0) is used, including uncertainty statistics.
std::vector<std::optional<RangeObservation>> associate_ranges(
    const Dataset&, const std::vector<Packet>&, const std::vector<Pose>&,
    int frame, const std::vector<Eigen::Vector2d>& pixels, int begin, int end,
    const Options&, RangeSelectionStats* stats = nullptr);
bool range_domain_valid(const RangeObservation&, const std::vector<Pose>&,
                        const Calibration&, const Options&);
struct HistoryMatch {
    std::size_t track;
    RangeObservation range;
    Eigen::Vector3d cached_world;
    cv::Point2d current_pixel;
};
struct PnpSolution {
    Pose body;
    cv::Mat inliers; // Rows index the input correspondences.
};
std::optional<PnpSolution> fit_metric_pnp(const std::vector<cv::Point3d>& objects,
    const std::vector<cv::Point2d>& images,const Calibration&,const Pose& previous,double dt);
std::optional<Eigen::Vector3d> rebuild_history_point(const RangeObservation&,
    const std::vector<Pose>&,int begin,int frame,const Calibration&,const Options&);
struct Frontend {
    std::vector<Packet> packets;
    std::vector<Pose> initial;
    std::vector<Track> tracks;
    std::vector<bool> initialized;
    std::vector<int> pnp_inliers;
    std::vector<PnpStats> pnp_stats;
    std::map<int,std::vector<HistoryMatch>> history_matches;
    bool streamed = false;
    std::string reason;
};
Frontend build_frontend(const Dataset&, const Options&, bool capture_history=false, bool stream=false);
} // namespace tracking
