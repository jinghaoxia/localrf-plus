#pragma once
#include <sys/types.h>
#include "tracking/core.hpp"

namespace tracking {
    // Owns the historical Python solver so CLI callers need no external launcher.
    class MotionCorrection {
    public:
        MotionCorrection() = default;
        ~MotionCorrection();
        MotionCorrection(const MotionCorrection &) = delete;
        MotionCorrection &operator=(const MotionCorrection &) = delete;
        void correct(int frame, double dt, const Calibration &, const Pose &previous, const std::vector<cv::Point3d> &,
                     const std::vector<cv::Point2d> &, const std::vector<std::size_t> &indices,
                     const std::vector<std::size_t> &tracks, PnpSolution &);

    private:
        void start(const Calibration &);
        pid_t pid_ = -1;
        int input_ = -1;
        int output_ = -1;
    };
} // namespace tracking
