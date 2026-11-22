/**
 * @file core.hpp
 * @author jinghao
 * @brief core interface for tracking
 * @date 2026-11-21
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <gtsam/geometry/Pose3.h>
#include <map>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace tracking {
    using Pose = gtsam::Pose3;
    using Vec6 = Eigen::Matrix<double, 6, 1>;
    using Mat6 = Eigen::Matrix<double, 6, 6>;

    /**
     * @brief the options of tracking
     */
    struct Options {
        int window = 5; ///< Number of frames in the sliding window
        int max_features = 600; ///< maximum number of feature points maintained per frame
        double association_radius_px = 2.; ///< maximum correlation distance(px) between the feature points and
                                           ///< the laser projections
        double range_floor = .05; ///< 径向距离观测的不确定度尺度下限（m）?
        double max_time_gap = .75; ///< 位姿插值或起始端外推所用支撑帧的最大时间间隔（s）?
        double max_extrapolation = .25; ///< 序列起始端位姿外推的时间上限（s）?
        bool allow_start_extrapolation = true; ///< 是否允许使用最初两帧向序列起始端外推 ?
        bool pnp_window_fallback = false; ///< 时间支撑缺失时，是否使用窗口内历史米制点回退求解 PnP ?
        unsigned seed = 42; ///< the seed used for random processes
    };

    /**
     * @brief interface of the calib.yaml file
     */
    struct Calibration {
        Eigen::Matrix3d K = Eigen::Matrix3d::Identity(); ///< camera intrinsic parameters
        Pose body_camera; ///< T_body_cam，body to camera, unit (m)
        Pose body_lidar; ///< T_body_lidar，body to lidar, ubit (m)
        int width = 0; ///< input image's width, unit (px)
        int height = 0; ///< input image's height, unit (px)
        int image_width = 640; ///< the processed image width
        int image_height = 0; ///< the processed image height
        std::int64_t origin_us = 0; ///< the UTC time origin, unit (\mu second)
    };

    /**
     * @brief Image and lidar pairing record
     */
    struct Pair {
        int index = 0; ///< index number that increase continuously from 0
        std::int64_t camera_us = 0; ///< timestamp of the image (\mu second)
        std::int64_t lidar_us = 0; ///< timestamp of the lidar scan (\mu second)
    };

    /**
     * @brief raw point that from point cloud
     */
    struct RawPoint {
        std::size_t id = 0; ///< the index recorded in the pcd file
        Eigen::Vector3d xyz = Eigen::Vector3d::Zero(); ///< P_lidar (m)
    };

    /**
     * @brief packet of image and raw point cloud
     */
    struct Packet {
        cv::Mat image; ///< processed image
        std::vector<RawPoint> points; ///< raw point cloud
    };

    /**
     * @brief interface of the dataset
     */
    struct Dataset {
        std::filesystem::path directory; ///< directory of the dataset
        Calibration calibration;
        std::vector<Pair> pairs;
        std::size_t full_count = 0; ///< total number of pairs

        /**
         * @brief get the raw point cloud
         *
         * @param frame the index of frame
         * @return std::vector<RawPoint> raw point cloud
         */
        [[nodiscard]]
        std::vector<RawPoint> read_scan(std::size_t frame) const;

        /**
         * @brief get the packet of processed image and raw point cloud
         *
         * @param frame the index of frame
         * @return Packet
         */
        [[nodiscard]]
        Packet read(std::size_t frame) const;
    };

    /**
     * @brief load the dataset
     *
     * @param directory the absolute path of dataset
     * @param end the end number of the dataset
     * @return Dataset
     */
    Dataset load_dataset(const std::filesystem::path &directory, std::size_t end);

    /**
     * @brief get the raw point cloud from the pcd file
     *
     * @param path the absolute path of the pcd file
     * @return std::vector<RawPoint>
     */
    std::vector<RawPoint> read_pcd(const std::filesystem::path &path);

    /**
     * @brief save the poses as TUM traj file
     *
     */
    void write_tum(const std::filesystem::path &, const Dataset &, const std::vector<Pose> &);

    /**
     * @brief 用图像时刻的载体位姿计算目标时刻位姿的时间支撑。
     */
    struct TimeSupport {
        int a = 0; ///< 第一个支撑位姿的帧索引；时间戳精确命中时 a == b。
        int b = 0; ///< 第二个支撑位姿的帧索引，插值或外推时 b > a。
        double alpha = 0.; ///< 系数 (t - t_a) / (t_b - t_a)；a == b 时为 0，起始端外推时为负。
        bool extrapolated = false; ///< 是否使用序列最初两帧向更早时刻外推。
    };
    std::optional<TimeSupport> time_support(const std::vector<Pair> &pairs, std::int64_t stamp, int begin, int end,
                                            const Options &options);
    Pose timed_pose(const std::vector<Pose> &poses, const TimeSupport &support);

    /**
     * @brief get the Skew-Symmetric Matrix with point
     */
    Eigen::Matrix3d skew(const Eigen::Vector3d &point);

    /**
     * @brief project 3D points in camera coordinate to pixel coordinate
     * @param camera_point 3D points in camera coordinate
     * @param K camera intrinsic matrix
     * @return 2D points in pixel coordinate
     */
    Eigen::Vector2d project(const Eigen::Vector3d &camera_point, const Eigen::Matrix3d &K);
    std::optional<Eigen::Vector3d> ray_sphere_point(const Pose &world_camera, const Eigen::Vector2d &pixel,
                                                    const Eigen::Matrix3d &K, const Eigen::Vector3d &lidar_center,
                                                    double range);

    struct Pixel {
        int frame = 0; ///< index of frame
        Eigen::Vector2d uv = Eigen::Vector2d::Zero(); ///< pixel coordinate
    };

    struct Track {
        std::size_t id = 0; ///< 前端内唯一的轨迹编号，新增特征时分配，跨帧跟踪时保持不变。
        std::vector<Pixel> pixels; ///< 按帧顺序追加的该特征像素观测。
    };

    /**
     * @brief 图像特征与原始激光回波关联得到的径向距离观测。
     */
    struct RangeObservation {
        int scan = 0; ///< 原始回波所属的配对扫描索引，当前关联实现中等于 frame。
        int frame = 0; ///< 被关联图像特征所在的帧索引。
        std::size_t raw_id = 0; ///< 被选中回波在原始 PCD 中的零基记录编号。
        Eigen::Vector3d raw_point = Eigen::Vector3d::Zero(); ///< 被选中回波在激光系中的原始坐标（m）。
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero(); ///< 被关联特征在处理图像中的像素坐标（px）。
        TimeSupport support; ///< 该扫描参考时刻的载体位姿时间支撑。
        double range = 0.; ///< 原始径向距离，即 raw_point.norm()（m），非相机 Z 深度。
        double sigma = .05; ///< 综合不确定度下限、邻域极差、像素偏差及时间项的测距不确定度尺度（m）。
        double pixel_distance = 0.; ///< 特征像素与被选中回波投影的欧氏距离（px）。
        double spread = 0.; ///< 关联邻域内原始径向距离的最大值减最小值（m）。
        int neighbors = 0; ///< 参与距离一致性检查及不确定度计算的邻域回波数量。
    };

    /**
     * @brief 一次径向距离关联的时间支撑、投影和去重结果统计。
     */
    struct RangeSelectionStats {
        bool time_supported = false; ///< 是否找到有效时间支撑，不表示距离关联已成功。
        int projected = 0; ///< 通过回波筛选、位于相机前方且投影落入图像的点数。
        int associated = 0; ///< 通过一致性、扰动稳定性及回波唯一性筛选的最终关联数。
    };

    /**
     * @brief 单帧米制 PnP 初始化的直接关联与历史回退统计。
     */
    struct PnpStats {
        RangeSelectionStats direct; ///< 首次直接尝试的测距关联统计，在位姿细化或历史回退前记录。
        int tracked = 0; ///< 通过双向 LK 检验及图像边界筛选的连续跟踪特征数。
        int direct_candidates = 0; ///< 首次直接尝试中，经射线与测距球面求交得到的 PnP 三维候选数。
        int history_candidates = 0; ///< 时间支撑缺失时，历史回退提供的 PnP 三维候选数。
        bool used_history = false; ///< 本帧是否通过历史米制点回退成功完成 PnP 初始化。
    };
    // Only pool A (raw_id % 2 == 0) is used, including uncertainty statistics.
    std::vector<std::optional<RangeObservation>> associate_ranges(const Dataset &, const std::vector<Packet> &,
                                                                  const std::vector<Pose> &, int frame,
                                                                  const std::vector<Eigen::Vector2d> &pixels, int begin,
                                                                  int end, const Options &,
                                                                  RangeSelectionStats *stats = nullptr);
    bool range_domain_valid(const RangeObservation &, const std::vector<Pose> &, const Calibration &, const Options &);
    /**
     * @brief 历史米制点与当前帧跟踪像素的对应关系。
     */
    struct HistoryMatch {
        std::size_t track; ///< 对应的连续 LK 特征轨迹编号。
        RangeObservation range; ///< 历史米制点的原始测距来源及其时间支撑。
        Eigen::Vector3d cached_world; ///< 历史测距建立并缓存的世界系三维点（m）。
        cv::Point2d current_pixel; ///< 同一轨迹在当前处理图像中的跟踪像素坐标（px）。
    };

    /**
     * @brief 通过内点数量及运动幅度检查的米制 PnP 解。
     */
    struct PnpSolution {
        Pose body; ///< 当前图像时刻载体系到世界系的位姿 T_world_body，平移单位为 m。
        cv::Mat inliers; ///< N×1 的 CV_32S
                         ///< 内点索引矩阵，每行索引输入的一组三维点与像素对应。
    };
    std::optional<PnpSolution> fit_metric_pnp(const std::vector<cv::Point3d> &objects,
                                              const std::vector<cv::Point2d> &images, const Calibration &,
                                              const Pose &previous, double dt);
    std::optional<Eigen::Vector3d> rebuild_history_point(const RangeObservation &, const std::vector<Pose> &, int begin,
                                                         int frame, const Calibration &, const Options &);

    struct Frontend {
        std::vector<Packet> packets; ///< 按帧索引保存的数据包，已释放的数据包保留空槽位。
        std::vector<Pose> initial; ///< the front-end output pose
        std::vector<Track> tracks; ///< 已建立的全部 LK 特征轨迹，按轨迹编号索引。
        std::vector<std::uint8_t> initialized; ///< 1 表示首帧锚点或 PnP 初始化成功，0 表示仅保留预测。
        std::vector<int> pnp_inliers; ///< inliers successfully obtained through PnP for each frame
        std::vector<PnpStats> pnp_stats; ///< 按帧记录的跟踪数量、直接关联与历史回退统计。
        std::map<int, std::vector<HistoryMatch>> history_matches; ///< 以当前帧索引为键的历史对应，仅在启用
                                                                  ///< capture_history 时记录。
        bool streamed = false; ///< 前端是否释放已用完的数据包，后续阶段据此重新读取扫描。
        std::string reason; ///< 首次米制初始化失败的原因；全部成功时为 "initialized"。
    };
    /**
     * 逐帧建立 LK 轨迹并估计米制位姿初值。
     * capture_history 为真时记录历史 PnP 候选对应。
     * release_processed_packets 为真时，每次更新后释放上一帧的图像与点云，保留帧索引和前端结果。
     */
    Frontend build_frontend(const Dataset &, const Options &, bool capture_history = false,
                            bool release_processed_packets = false);
} // namespace tracking
