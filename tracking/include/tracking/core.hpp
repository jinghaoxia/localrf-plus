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
    int window = 5, max_features = 600, max_tracks = 400, iterations = 30, outer_iterations = 2;
    double pixel_sigma = 1., range_floor = .05, association_radius_px = 2.;
    double rotation_scale = .017453292519943295, translation_scale = .05;
    double rank_relative = 1e-6, rank_absolute = .01, huber = 1.345;
    double max_time_gap = .75, max_extrapolation = .25;
    bool directional = true, use_ranges = true, use_scans = true, allow_start_extrapolation = true;
    bool refresh_range_associations = true;
    bool pnp_guide_car_filter = false;
    bool pnp_window_fallback = false;
    bool scan_front_filter = false; // Dataset-specific foreground-box ablation, in body coordinates.
    bool scan_spatial_groups = false; // Contiguous first-body XY regions instead of interleaved cell hashes.
    double scan_variance_floor = .04; // Uncalibrated conservative floor; zero is an explicit ablation.
    std::string visual_motion = "raw"; // Joint raw observations; compressed modes are diagnostic controls.
    double uniform_step_scale = 1.;
    std::vector<double> reference_step_norms; // Optional same-window directional run, never GT.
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
    std::string reason;
};
Frontend build_frontend(const Dataset&, const Options&, bool capture_history=false);
struct Landmark {
    std::size_t id = 0;
    Eigen::Vector3d point = Eigen::Vector3d::Zero();
    std::vector<Pixel> pixels;
    std::optional<RangeObservation> range;
};
std::vector<Landmark> make_landmarks(const Dataset&, const Frontend&,
    const std::vector<Pose>&, int begin, int end, const Options&);

struct IcpCorrespondence {
    Eigen::Vector3d point, center, normal;
    double sqrt_weight = 1.; // Includes spatial budget, association-time Huber and metre sigma.
    bool reverse = false;
    unsigned group = 0;
};
struct ScanConstraint {
    int first = 0, second = 0;
    TimeSupport first_support, second_support;
    Pose reference_pose; // Association pose only; NEVER an independently fitted motion measurement.
    std::vector<IcpCorrespondence> correspondences;
    Eigen::MatrixXd projection; // Retained residual-space directions, rows <= 6, columns = correspondences.
    Eigen::MatrixXd sqrt_information = Eigen::MatrixXd::Zero(0,6); // Local diagnostic Jacobian, not a pose factor.
    Eigen::VectorXd eigenvalues;
    std::size_t pairs = 0;
    std::size_t first_points = 0, second_points = 0;
    double initial_support_first = 0., initial_support_second = 0.;
    int direction_support_rejections = 0, geometric_rank = 0;
    double cost = 0., block_consistency = 0., association_consistency = 0.;
    Eigen::Vector4d group_weights = Eigen::Vector4d::Zero();
    Eigen::Vector4i group_ranks = Eigen::Vector4i::Zero();
    std::string reason;
    std::vector<std::size_t> first_ids, second_ids;
};
// Pool B: first scan ids %4==3, second scan ids %4==1. Adjacent edges do not reuse raw IDs.
ScanConstraint associate_scan(const std::vector<RawPoint>& first,
    const std::vector<RawPoint>& second, const Pose& initial, const Options&, const Pose& body_lidar = Pose());
std::pair<Eigen::VectorXd,Eigen::MatrixXd> icp_residual(const ScanConstraint&, const Pose&, bool derivatives = true);

struct MotionConstraint {
    int begin = 0, end = 0;
    std::vector<Pose> reference;
    // Validity only: these source associations add no residual or information.
    std::vector<RangeObservation> association_guards;
    Eigen::MatrixXd sqrt_information; // Window-wide correlations; columns use motion_coordinates().
    Eigen::VectorXd offset;
    double rotation_scale = 1., translation_scale = 1.;
    std::string components;
};
Eigen::VectorXd motion_coordinates(const MotionConstraint&, const std::vector<Pose>&);

struct Graph {
    int begin = 0, end = 0;
    Calibration calibration;
    std::vector<Pose> poses; // Global frame indexing, only (begin,end) variables.
    std::vector<Landmark> landmarks;
    std::vector<ScanConstraint> scans;
    std::optional<MotionConstraint> motion;
};
// Reassociate only R observations, preserving optimized points and visual tracks.
int refresh_ranges(Graph&, const Dataset&, const Frontend&, const Options&);
struct PointBlock {
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    Eigen::Vector3d g = Eigen::Vector3d::Zero();
    Eigen::MatrixXd cross;
    // Whitened, robustly weighted rows, before forming normal equations.
    Eigen::MatrixXd pose_jacobian, point_jacobian;
    Eigen::VectorXd residual, raw_residual, sqrt_weights;
};
struct Linearization {
    Eigen::MatrixXd H;
    Eigen::VectorXd g;
    std::vector<PointBlock> points;
    Eigen::MatrixXd scan_jacobian;
    Eigen::VectorXd scan_residual, scan_raw_residual, scan_sqrt_weights;
    Eigen::MatrixXd motion_jacobian;
    Eigen::VectorXd motion_residual, motion_raw_residual, motion_sqrt_weights;
    double cost = 0.;
    std::size_t pixels = 0, ranges = 0, scan_rows = 0;
};
struct Reduced {
    Eigen::MatrixXd H;
    Eigen::VectorXd g;
    std::vector<Eigen::Vector3d> point_step_constant;
    std::vector<Eigen::MatrixXd> point_step_pose;
    Eigen::MatrixXd visual_jacobian;
    Eigen::VectorXd visual_residual;
};
Linearization linearize(const Graph&, const Options&, bool include_ranges = true,
                        bool include_scans = true, bool derivatives = true);
Reduced schur(const Linearization&);
struct StepRecord {
    int iteration = 0, rank = 0, rejected = 0;
    int association_rejections = 0;
    int source_conflicts = 0, group_rejections = 0, numerical_rank = 0;
    int visual_rank = 0, lidar_rank = 0;
    double visual_min_retention = 1.;
    double cost_before = 0., cost_after = 0., damping = 0., step_norm = 0., weak_step_norm = 0.;
    bool accepted = false;
};
struct Result {
    Graph graph;
    bool converged = false;
    std::string reason;
    double initial_cost = 0., final_cost = 0., pixel_rmse = 0., range_rmse = 0.;
    int iterations = 0, rejected = 0, rank = 0, dimension = 0, latest_rank = 0;
    int association_rejections = 0;
    int source_conflicts = 0, group_rejections = 0, numerical_rank = 0;
    int visual_rank = 0, lidar_rank = 0, removed_landmarks = 0, removed_ranges = 0;
    double visual_min_retention = 1.;
    Eigen::VectorXd eigenvalues, latest_eigenvalues, gradient;
    Eigen::MatrixXd information, strong_basis;
    std::vector<StepRecord> steps;
};
MotionConstraint condense_visual_motion(const Result&, const Options&, const std::string& components);
Result solve(Graph graph, const Options&,
    const std::function<bool(const Graph&)>& extra_domain = {},
    const std::function<void(const StepRecord&)>& progress = {});
} // namespace tracking
