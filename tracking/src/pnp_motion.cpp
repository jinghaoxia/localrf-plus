#include "pnp_motion.hpp"
#include <cerrno>
#include <csignal>
#include <pthread.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;

namespace tracking {
    static void transfer(int fd, void *buffer, size_t n, bool send) {
        auto p = static_cast<char *>(buffer);
        while (n) {
            ssize_t count;
            if (send) {
                sigset_t blocked, previous;
                sigemptyset(&blocked);
                sigaddset(&blocked, SIGPIPE);
                pthread_sigmask(SIG_BLOCK, &blocked, &previous);
                count = ::write(fd, p, n);
                const int error = errno;
                if (count < 0 && error == EPIPE && !sigismember(&previous, SIGPIPE)) {
                    timespec timeout{0, 0};
                    sigtimedwait(&blocked, nullptr, &timeout);
                }
                pthread_sigmask(SIG_SETMASK, &previous, nullptr);
                errno = error;
            } else {
                count = ::read(fd, p, n);
            }
            if (count < 0 && errno == EINTR)
                continue;
            if (count <= 0)
                throw std::runtime_error("detector connection closed");
            p += count;
            n -= count;
        }
    }
    void MotionCorrection::start(const Calibration &c) {
        if (pid_ > 0)
            return;
        int requests[2], replies[2];
        if (pipe(requests) != 0)
            throw std::runtime_error("cannot create PnP request pipe");
        if (pipe(replies) != 0) {
            close(requests[0]);
            close(requests[1]);
            throw std::runtime_error("cannot create PnP response pipe");
        }
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_adddup2(&actions, requests[0], STDIN_FILENO);
        posix_spawn_file_actions_adddup2(&actions, replies[1], STDOUT_FILENO);
        for (int fd: {requests[0], requests[1], replies[0], replies[1]})
            posix_spawn_file_actions_addclose(&actions, fd);
        char *args[] = {const_cast<char *>(TRACKING_PYTHON), const_cast<char *>(TRACKING_PNP_SCRIPT), nullptr};
        const int error = posix_spawn(&pid_, TRACKING_PYTHON, &actions, nullptr, args, environ);
        posix_spawn_file_actions_destroy(&actions);
        close(requests[0]);
        close(replies[1]);
        if (error != 0) {
            close(requests[1]);
            close(replies[0]);
            pid_ = -1;
            throw std::runtime_error("cannot launch PnP motion correction");
        }
        input_ = requests[1];
        output_ = replies[0];
        std::vector<double> calibration;
        const auto body_camera = c.body_camera.matrix();
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                calibration.push_back(body_camera(i, j));
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                calibration.push_back(c.K(i, j));
        transfer(input_, calibration.data(), calibration.size() * sizeof(double), true);
    }

    MotionCorrection::~MotionCorrection() {
        if (input_ >= 0)
            close(input_);
        if (output_ >= 0)
            close(output_);
        if (pid_ > 0) {
            int status;
            while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {
            }
        }
    }
    void MotionCorrection::correct(int frame, double dt, const Calibration &c, const Pose &prev,
                                   const std::vector<cv::Point3d> &xyz, const std::vector<cv::Point2d> &uv,
                                   const std::vector<std::size_t> &indices, const std::vector<std::size_t> &tracks,
                                   PnpSolution &fit) {
        const auto raw = prev.between(fit.body);
        if (std::abs(raw.x()) >= .06)
            return;
        start(c);
        const int request = input_, reply = output_;
        int header[2] = {int(xyz.size()), frame};
        std::vector<int> ids;
        std::vector<double> payload{dt};
        const auto append = [&](const auto &matrix) {
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    payload.push_back(matrix(i, j));
        };
        append(raw.matrix());
        auto camera = prev.compose(c.body_camera);
        for (size_t i = 0; i < xyz.size(); i++) {
            ids.push_back(tracks.at(indices.at(i)));
            auto p = camera.transformTo(Eigen::Vector3d(xyz[i].x, xyz[i].y, xyz[i].z));
            payload.insert(payload.end(), {p.x(), p.y(), p.z(), uv[i].x, uv[i].y});
        }
        transfer(request, header, sizeof(header), true);
        transfer(request, ids.data(), sizeof(int) * ids.size(), true);
        transfer(request, payload.data(), sizeof(double) * payload.size(), true);
        int branch = 0;
        transfer(reply, &branch, sizeof(branch), false);
        if (!branch)
            return;
        int nin = 0;
        Eigen::Matrix<double, 4, 4, Eigen::RowMajor> relative;
        transfer(reply, &nin, sizeof(nin), false);
        if (nin < 10 || nin > header[0])
            throw std::runtime_error("invalid alternate support");
        transfer(reply, relative.data(), 16 * sizeof(double), false);
        cv::Mat inliers(nin, 1, CV_32S);
        transfer(reply, inliers.data, nin * sizeof(int), false);
        fit = {prev.compose(Pose(relative)), inliers};
    }
} // namespace tracking
