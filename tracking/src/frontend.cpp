/**
 * @file frontend.cpp
 * @author jinghao
 * @brief
 * @date 2026-11-21
 *
 * @copyright Copyright (c) 2026
 *
 */
#include "tracking/core.hpp"
#include "pnp_motion.hpp"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/flann.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <set>
#include <stdexcept>

namespace tracking {
    namespace {
        cv::Mat cv_intrinsics(const Calibration &c) {
            cv::Mat K(3, 3, CV_64F);
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    K.at<double>(row, col) = c.K(row, col);
            return K;
        }
        bool in_image(const Eigen::Vector2d &pixel, const Calibration &c, double margin = 3.) {
            return pixel.allFinite() && pixel.x() >= margin && pixel.y() >= margin &&
                   pixel.x() < c.image_width - margin && pixel.y() < c.image_height - margin;
        }
        struct Projected {
            const RawPoint *raw = nullptr;
            Eigen::Vector2d pixel;
            double z = 0.;
        };
        std::vector<cv::Point2f> corners(const cv::Mat &image, const std::vector<cv::Point2f> &existing, int maximum) {
            if (maximum <= 0)
                return {};
            cv::Mat mask(image.size(), CV_8U, cv::Scalar(255));
            for (const auto &point: existing)
                cv::circle(mask, point, 8, cv::Scalar(0), -1);
            std::vector<cv::Point2f> all;
            cv::goodFeaturesToTrack(image, all, maximum * 3, .01, 8, mask, 7);
            std::array<std::vector<cv::Point2f>, 24> bins;
            for (const auto &p: all) {
                if (p.x < 8 || p.y < 8 || p.x >= image.cols - 8 || p.y >= image.rows - 8)
                    continue;
                const int cell = std::clamp(static_cast<int>(p.x * 6 / image.cols), 0, 5) +
                                 6 * std::clamp(static_cast<int>(p.y * 4 / image.rows), 0, 3);
                bins[cell].push_back(p);
            }
            std::vector<cv::Point2f> result;
            for (std::size_t rank = 0; result.size() < static_cast<std::size_t>(maximum); ++rank) {
                bool any = false;
                for (const auto &bin: bins) {
                    if (rank < bin.size() && result.size() < static_cast<std::size_t>(maximum)) {
                        result.push_back(bin[rank]);
                        any = true;
                    }
                }
                if (!any)
                    break;
            }
            return result;
        }
    } // namespace

    std::vector<std::optional<RangeObservation>>
    associate_ranges(const Dataset &data, const std::vector<Packet> &packets, const std::vector<Pose> &poses, int frame,
                     const std::vector<Eigen::Vector2d> &pixels, int begin, int end, const Options &options,
                     RangeSelectionStats *stats) {
        if (stats)
            *stats = {};
        std::vector<std::optional<RangeObservation>> result(pixels.size());
        if (frame < begin || frame >= end || end > static_cast<int>(poses.size()) ||
            frame >= static_cast<int>(packets.size()) || options.association_radius_px <= 0)
            return result;
        const auto support = time_support(data.pairs, data.pairs.at(frame).lidar_us, begin, end, options);
        if (!support)
            return result;
        if (stats)
            stats->time_supported = true;
        const auto &c = data.calibration;
        const Pose world_lidar = timed_pose(poses, *support).compose(c.body_lidar);
        const Pose camera_lidar = poses.at(frame).compose(c.body_camera).inverse().compose(world_lidar);
        std::vector<Projected> projected;
        const auto &packet = packets.at(frame);
        for (const auto &point: packet.points) {
            if (point.id % 2 != 0 || !point.xyz.allFinite() || point.xyz.norm() < .5 || point.xyz.norm() > 45.)
                continue;
            const auto camera_point = camera_lidar.transformFrom(point.xyz);
            if (camera_point.z() <= .2)
                continue;
            const auto uv = project(camera_point, c.K);
            if (in_image(uv, c, 0.))
                projected.push_back({&point, uv, camera_point.z()});
        }
        if (stats)
            stats->projected = static_cast<int>(projected.size());
        if (projected.size() < 3)
            return result;
        cv::Mat coordinates(static_cast<int>(projected.size()), 2, CV_32F);
        for (std::size_t i = 0; i < projected.size(); ++i) {
            coordinates.at<float>(static_cast<int>(i), 0) = static_cast<float>(projected[i].pixel.x());
            coordinates.at<float>(static_cast<int>(i), 1) = static_cast<float>(projected[i].pixel.y());
        }
        cv::flann::Index tree(coordinates, cv::flann::KDTreeIndexParams(1));
        const int k = std::min<int>(32, projected.size());
        cv::Mat query(1, 2, CV_32F), indices(1, k, CV_32S), distances(1, k, CV_32F);
        struct Proposal {
            std::size_t pixel_index;
            RangeObservation observation;
        };
        std::vector<Proposal> proposals;
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            if (!in_image(pixels[i], c))
                continue;
            query.at<float>(0, 0) = static_cast<float>(pixels[i].x());
            query.at<float>(0, 1) = static_cast<float>(pixels[i].y());
            tree.knnSearch(query, indices, distances, k, cv::flann::SearchParams(-1));
            if (distances.at<float>(0, 0) > options.association_radius_px * options.association_radius_px)
                continue;
            const auto &nearest = projected.at(indices.at<int>(0, 0));
            std::vector<double> ranges;
            std::vector<int> neighbors;
            for (int j = 0; j < k && distances.at<float>(0, j) <= 64.; ++j) {
                const int index = indices.at<int>(0, j);
                neighbors.push_back(index);
                ranges.push_back(projected.at(index).raw->xyz.norm());
            }
            if (ranges.size() < 3)
                continue;
            std::sort(ranges.begin(), ranges.end());
            const double spread = ranges.back() - ranges.front();
            const double measured = nearest.raw->xyz.norm(), median = ranges[ranges.size() / 2];
            // Reject discontinuities instead of fitting a plane through a range jump.
            if (spread > .25 || std::abs(measured - median) > .12)
                continue;
            bool stable = true;
            // The raw owner must remain selected under small right SE(3) perturbations.
            for (int axis = 0; axis < 6 && stable; ++axis)
                for (int sign: {-1, 1}) {
                    Vec6 delta = Vec6::Zero();
                    delta[axis] = sign * (axis < 3 ? .0002 : .001);
                    const Pose trial = camera_lidar.compose(Pose::Expmap(delta));
                    double best = std::numeric_limits<double>::infinity();
                    std::size_t owner = 0;
                    for (const int index: neighbors) {
                        const auto point = trial.transformFrom(projected[index].raw->xyz);
                        if (point.z() <= .2)
                            continue;
                        const double distance = (project(point, c.K) - pixels[i]).squaredNorm();
                        if (distance < best) {
                            best = distance;
                            owner = projected[index].raw->id;
                        }
                    }
                    if (owner != nearest.raw->id ||
                        best > options.association_radius_px * options.association_radius_px) {
                        stable = false;
                        break;
                    }
                }
            if (!stable)
                continue;
            const double pixel_distance = std::sqrt(distances.at<float>(0, 0));
            const double angular = measured * (pixel_distance + 1.) / std::min(c.K(0, 0), c.K(1, 1));
            const double offset =
                    std::abs(static_cast<double>(data.pairs[frame].lidar_us - data.pairs[frame].camera_us)) / 1e6;
            const double interval =
                    static_cast<double>(data.pairs[support->b].camera_us - data.pairs[support->a].camera_us) / 1e6;
            const double time_model = .02 * (offset / .25 + interval / .5);
            const double sigma = std::sqrt(options.range_floor * options.range_floor + spread * spread / 4. +
                                           angular * angular + time_model * time_model);
            RangeObservation observation;
            observation.scan = observation.frame = frame;
            observation.raw_id = nearest.raw->id;
            observation.raw_point = nearest.raw->xyz;
            observation.pixel = pixels[i];
            observation.support = *support;
            observation.range = measured;
            observation.sigma = sigma;
            observation.pixel_distance = pixel_distance;
            observation.spread = spread;
            observation.neighbors = static_cast<int>(ranges.size());
            proposals.push_back({i, observation});
        }
        std::stable_sort(proposals.begin(), proposals.end(), [](const auto &a, const auto &b) {
            return a.observation.pixel_distance < b.observation.pixel_distance;
        });
        std::set<std::size_t> used;
        for (const auto &proposal: proposals)
            if (used.insert(proposal.observation.raw_id).second)
                result[proposal.pixel_index] = proposal.observation;
        if (stats)
            stats->associated = static_cast<int>(used.size());
        return result;
    }

    bool range_domain_valid(const RangeObservation &observation, const std::vector<Pose> &poses, const Calibration &c,
                            const Options &options) {
        try {
            const auto world_lidar = timed_pose(poses, observation.support).compose(c.body_lidar);
            const auto point = poses.at(observation.frame)
                                       .compose(c.body_camera)
                                       .transformTo(world_lidar.transformFrom(observation.raw_point));
            return point.allFinite() && point.z() > .1 &&
                   (project(point, c.K) - observation.pixel).norm() <= options.association_radius_px + 1e-6;
        } catch (const std::exception &) {
            return false;
        }
    }

    std::optional<PnpSolution> fit_metric_pnp(const std::vector<cv::Point3d> &objects,
                                              const std::vector<cv::Point2d> &images, const Calibration &c,
                                              const Pose &previous, double dt) {
        if (objects.size() != images.size())
            throw std::invalid_argument("unpaired PnP inputs");
        if (objects.size() < 12)
            return {};
        cv::Mat rvec, tvec, inliers, rotation;
        const auto K = cv_intrinsics(c);
        try {
            if (!cv::solvePnPRansac(objects, images, K, cv::noArray(), rvec, tvec, false, 100, 3., .999, inliers,
                                    cv::SOLVEPNP_EPNP) ||
                inliers.rows < 10)
                return {};
            std::vector<cv::Point3d> inlier_objects;
            std::vector<cv::Point2d> inlier_images;
            for (int row = 0; row < inliers.rows; ++row) {
                const int i = inliers.at<int>(row);
                inlier_objects.push_back(objects[i]);
                inlier_images.push_back(images[i]);
            }
            if (!cv::solvePnP(inlier_objects, inlier_images, K, cv::noArray(), rvec, tvec, true,
                              cv::SOLVEPNP_ITERATIVE))
                return {};
            cv::Rodrigues(rvec, rotation);
        } catch (const cv::Exception &) {
            return {};
        }
        Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col)
                matrix(row, col) = rotation.at<double>(row, col);
            matrix(row, 3) = tvec.at<double>(row);
        }
        if (!matrix.allFinite())
            return {};
        const Pose body = Pose(matrix).inverse().compose(c.body_camera.inverse());
        const Pose relative = previous.between(body);
        if (relative.translation().norm() > std::max(.5, 2. * dt) ||
            gtsam::Rot3::Logmap(relative.rotation()).norm() > std::max(.261799, 1.047198 * dt))
            return {};
        return PnpSolution{body, inliers};
    }

    std::optional<Eigen::Vector3d> rebuild_history_point(const RangeObservation &r, const std::vector<Pose> &poses,
                                                         int begin, int frame, const Calibration &c,
                                                         const Options &options) {
        if (r.frame < begin || r.frame >= frame || r.support.a < begin || r.support.b >= frame ||
            !range_domain_valid(r, poses, c, options))
            return {};
        const auto center = timed_pose(poses, r.support).compose(c.body_lidar).translation();
        return ray_sphere_point(poses.at(r.frame).compose(c.body_camera), r.pixel, c.K, center, r.range);
    }

    Frontend build_frontend(const Dataset &data, const Options &options, bool capture_history,
                            bool release_processed_packets) {
        if (options.max_features < 12)
            throw std::invalid_argument("max_features must be at least 12");
        if (data.pairs.size() < 2)
            throw std::invalid_argument("frontend requires at least two frames");
        cv::setRNGSeed(static_cast<int>(options.seed));
        Frontend front;
        front.streamed = release_processed_packets;
        const std::size_t count = data.pairs.size();
        front.initial.assign(count, Pose());
        front.initialized.assign(count, false);
        front.pnp_inliers.assign(count, 0);
        front.initialized[0] = true;
        front.pnp_stats.resize(count);
        // Keys are continuous LK track IDs. A fallback inlier never renews its depth.
        struct MetricPoint {
            Eigen::Vector3d world;
            RangeObservation range;
        };
        std::map<std::size_t, MetricPoint> history;
        MotionCorrection motion_correction;
        std::vector<cv::Point2f> active;
        std::vector<std::size_t> active_ids;
        const auto append_corners = [&](int frame) {
            const auto added =
                    corners(front.packets[frame].image, active, options.max_features - static_cast<int>(active.size()));
            for (const auto &point: added) {
                const std::size_t id = front.tracks.size();
                front.tracks.push_back({id, {{frame, Eigen::Vector2d(point.x, point.y)}}});
                active.push_back(point);
                active_ids.push_back(id);
            }
        };
        for (std::size_t frame = 0; frame < count; ++frame) {
            front.packets.push_back(data.read(frame));
            // corner detection for the first frame
            if (frame == 0) {
                append_corners(0);
                continue;
            }
            // get the initial pose
            const double dt = static_cast<double>(data.pairs[frame].camera_us - data.pairs[frame - 1].camera_us) / 1e6;
            front.initial[frame] = front.initial[frame - 1];
            if (frame >= 2 && front.initialized[frame - 1]) {
                const double old_dt =
                        static_cast<double>(data.pairs[frame - 1].camera_us - data.pairs[frame - 2].camera_us) / 1e6;
                front.initial[frame] = front.initial[frame - 1].compose(Pose::Expmap(
                        Pose::Logmap(front.initial[frame - 2].between(front.initial[frame - 1])) * (dt / old_dt)));
            }
            std::vector<cv::Point2f> next, back;
            std::vector<unsigned char> status, back_status;
            std::vector<float> errors, back_errors;
            if (!active.empty()) {
                cv::calcOpticalFlowPyrLK(front.packets[frame - 1].image, front.packets[frame].image, active, next,
                                         status, errors, cv::Size(21, 21), 4,
                                         cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, .01));
                cv::calcOpticalFlowPyrLK(front.packets[frame].image, front.packets[frame - 1].image, next, back,
                                         back_status, back_errors, cv::Size(21, 21), 4,
                                         cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, .01));
            }
            std::vector<cv::Point2f> previous_good, current_good;
            std::vector<std::size_t> ids;
            for (std::size_t i = 0; i < active.size(); ++i) {
                if (!status[i] || !back_status[i] || cv::norm(back[i] - active[i]) > .8 ||
                    !in_image(Eigen::Vector2d(next[i].x, next[i].y), data.calibration, 8.))
                    continue;
                previous_good.push_back(active[i]);
                current_good.push_back(next[i]);
                ids.push_back(active_ids[i]);
                front.tracks[active_ids[i]].pixels.push_back(
                        {static_cast<int>(frame), Eigen::Vector2d(next[i].x, next[i].y)});
            }
            std::vector<Eigen::Vector2d> previous_pixels;
            for (const auto &point: previous_good)
                previous_pixels.emplace_back(point.x, point.y);
            const int window_begin = std::max(0, static_cast<int>(frame) + 1 - options.window);
            for (auto it = history.begin(); it != history.end();) {
                if (std::min(it->second.range.frame, it->second.range.support.a) < window_begin)
                    it = history.erase(it);
                else
                    ++it;
            }
            auto &stats = front.pnp_stats[frame];
            stats.tracked = static_cast<int>(ids.size());
            bool initialized = false;
            std::size_t max_direct_candidates = 0;
            std::map<std::size_t, MetricPoint> new_depths;
            for (int iteration = 0; iteration < 2; ++iteration) {
                RangeSelectionStats selection;
                const auto ranges =
                        associate_ranges(data, front.packets, front.initial, static_cast<int>(frame) - 1,
                                         previous_pixels, 0, static_cast<int>(frame) + 1, options, &selection);
                std::vector<cv::Point3d> objects;
                std::vector<cv::Point2d> images;
                std::vector<std::size_t> indices;
                for (std::size_t i = 0; i < ranges.size(); ++i)
                    if (ranges[i]) {
                        const auto lidar =
                                timed_pose(front.initial, ranges[i]->support).compose(data.calibration.body_lidar);
                        const auto point = ray_sphere_point(
                                front.initial[frame - 1].compose(data.calibration.body_camera), previous_pixels[i],
                                data.calibration.K, lidar.translation(), ranges[i]->range);
                        if (point) {
                            objects.emplace_back(point->x(), point->y(), point->z());
                            images.emplace_back(current_good[i]);
                            indices.push_back(i);
                        }
                    }
                max_direct_candidates = std::max(max_direct_candidates, objects.size());
                // Report the first direct attempt, before refinement or fallback.
                if (iteration == 0) {
                    stats.direct = selection;
                    stats.direct_candidates = static_cast<int>(objects.size());
                }
                const bool fallback = options.pnp_window_fallback && !selection.time_supported;
                if (fallback) {
                    for (std::size_t i = 0; i < ids.size(); ++i) {
                        const auto it = history.find(ids[i]);
                        if (it == history.end())
                            continue;
                        indices.push_back(i);
                        const auto &point = it->second.world;
                        objects.emplace_back(point.x(), point.y(), point.z());
                        images.emplace_back(current_good[i]);
                        if (capture_history)
                            front.history_matches[frame].push_back({ids[i], it->second.range, point, current_good[i]});
                    }
                    stats.history_candidates = static_cast<int>(objects.size());
                }
                auto fit = fit_metric_pnp(objects, images, data.calibration, front.initial[frame - 1], dt);
                if (!fit)
                    break;
                motion_correction.correct(frame, dt, data.calibration, front.initial[frame - 1],
                                          objects, images, indices, ids, *fit);
                const auto &candidate = fit->body;
                const auto &inliers = fit->inliers;
                front.initial[frame] = candidate;
                initialized = true;
                front.pnp_inliers[frame] = inliers.rows;
                stats.used_history = fallback;
                if (fallback)
                    break; // Frozen world points cannot benefit from re-associating this
                           // scan.
                if (!options.pnp_window_fallback || !front.initialized[frame - 1])
                    continue;
                // The scan interpolation can depend on the newly refined pose.
                // Rebuild each accepted depth at that pose before retaining it.
                new_depths.clear();
                for (int row = 0; row < inliers.rows; ++row) {
                    const auto i = indices[inliers.at<int>(row)];
                    const auto &r = *ranges[i];
                    if (!front.initialized[r.support.a] && r.support.a != static_cast<int>(frame))
                        continue;
                    if (!front.initialized[r.support.b] && r.support.b != static_cast<int>(frame))
                        continue;
                    if (!range_domain_valid(r, front.initial, data.calibration, options))
                        continue;
                    const auto center =
                            timed_pose(front.initial, r.support).compose(data.calibration.body_lidar).translation();
                    const auto point = ray_sphere_point(front.initial[frame - 1].compose(data.calibration.body_camera),
                                                        r.pixel, data.calibration.K, center, r.range);
                    if (!point)
                        continue;
                    const auto local = candidate.compose(data.calibration.body_camera).transformTo(*point);
                    if (local.z() <= .1 ||
                        (project(local, data.calibration.K) - Eigen::Vector2d(current_good[i].x, current_good[i].y))
                                        .norm() > 3.)
                        continue;
                    new_depths.emplace(ids[i], MetricPoint{*point, r});
                }
            }
            for (const auto &[id, point]: new_depths)
                history.insert_or_assign(id, point);
            front.initialized[frame] = initialized;
            if (!initialized && front.reason.empty())
                front.reason = "metric_initialization_failed_at_" + std::to_string(frame);
            active = std::move(current_good);
            active_ids = std::move(ids);
            append_corners(static_cast<int>(frame));
            if (release_processed_packets) {
                front.packets[frame - 1].image.release();
                std::vector<RawPoint>().swap(front.packets[frame - 1].points);
            }
            std::cout << "frontend " << frame + 1 << '/' << count << " tracks=" << previous_pixels.size()
                      << " range_candidates=" << max_direct_candidates
                      << " history_candidates=" << stats.history_candidates << " pnp=" << front.pnp_inliers[frame]
                      << " initialized=" << initialized << std::endl;
        }
        if (front.reason.empty())
            front.reason = "initialized";
        return front;
    }

} // namespace tracking
