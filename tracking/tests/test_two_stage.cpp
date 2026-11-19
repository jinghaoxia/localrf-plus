#include "tracking/two_stage.hpp"
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace tracking;
namespace {
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::vector<std::string> fields(const std::string &row) {
    std::istringstream s(row);
    std::vector<std::string> result;
    std::string cell;
    while (std::getline(s, cell, ','))
        result.push_back(cell);
    return result;
}
void check_window(const std::filesystem::path &out) {
    Dataset data;
    auto &c = data.calibration;
    c.K << 320, 0, 320, 0, 320, 200, 0, 0, 1;
    c.image_width = 640;
    c.image_height = 400;
    c.body_lidar = Pose(gtsam::Rot3::Rz(.12), Eigen::Vector3d(.6, -.3, .2));
    c.body_camera = Pose(gtsam::Rot3::Ry(.04), Eigen::Vector3d(.1, .2, 0));
    Vec6 velocity;
    velocity << .01, -.012, .025, .15, .06, .03;
    auto truth = [&](double t) { return Pose::Expmap(t * velocity); };
    std::vector<Eigen::Vector3d> scene;
    for (int x = -65; x <= 65; ++x)
        for (int y = -50; y <= 50; ++y)
            scene.emplace_back(.18 * x, .18 * y, 8);
    for (int z = -8; z <= 60; ++z)
        for (int j = -50; j <= 50; ++j) {
            scene.emplace_back(10, j * .18, z * .18);
            scene.emplace_back(j * .18, -8, z * .18);
        }
    Frontend front;
    for (int i = 0; i < 8; ++i) {
        const double time = .5 * i, offset = i % 2 ? .10 : .04;
        data.pairs.push_back(
            {i, int64_t(i) * 500000, int64_t(i) * 500000 + int64_t(std::lround(offset * 1e6))});
        // Offset the seed to exercise both directions of the image fit.
        const auto perturbation = Pose(gtsam::Rot3::Ry(.001 * (i % 2)), Eigen::Vector3d(.004 * (i % 2), 0, 0));
        front.initial.push_back(truth(time).compose(perturbation));
        front.initialized.push_back(i != 2 && i != 3 && i != 7);
        front.pnp_stats.emplace_back();
        front.packets.emplace_back();
        if (i == 7)
            continue;
        const Pose scan = truth(time + offset).compose(c.body_lidar);
        for (size_t j = 0; j < scene.size(); ++j)
            front.packets.back().points.push_back({j, scan.transformTo(scene[j])});
    }
    for (int x = -12; x <= 12; ++x)
        for (int y = -7; y <= 7; ++y) {
            Track t;
            t.id = front.tracks.size();
            const Eigen::Vector3d world(x * .48, y * .48, 8.);
            for (int i = 0; i < 8; ++i)
                t.pixels.push_back({i, project(truth(.5 * i).compose(c.body_camera).transformTo(world), c.K)});
            front.tracks.push_back(t);
        }
    require(run_two_stage(data, front, out) == 3, "final empty scan must be diagnostic only");
    const auto s = YAML::LoadFile((out / "summary.yaml").string());
    require(s["exported_frames"].as<int>() == 7, "valid scans must register with and without XY");
    require(s["visual_xy_frames"].as<int>() == 4 && s["visual_plane_refined_frames"].as<int>() == 4,
            "bidirectional reprojection and plane refinement must pass on observed pairs only");
    std::ifstream stats(out / "two_stage.csv");
    std::string row;
    std::getline(stats, row);
    while (std::getline(stats, row)) {
        const auto v = fields(row);
        int i = std::stoi(v[0]);
        require(std::stoi(v[9]) <= 4 && std::stoi(v[10]) == std::min(i, 4),
                "history exceeds five-frame window");
        if (i == 6)
            require(v[9] == "2", "old successful frames must expire across observation gaps");
        if (i == 2 || i == 3)
            require(v[6] == "0", "pure prediction must not activate XY");
    }
    std::ifstream traj(out / "trajectory.tum");
    int frame = 0;
    while (std::getline(traj, row)) {
        std::istringstream ss(row);
        double ts, x, y, z, qx, qy, qz, qw;
        require(bool(ss >> ts >> x >> y >> z >> qx >> qy >> qz >> qw), "malformed TUM");
        const Pose est(gtsam::Rot3::Quaternion(qw, qx, qy, qz), Eigen::Vector3d(x, y, z));
        const auto error = truth(.5 * frame).between(est);
        require(std::abs(ts - .5 * frame) < 1e-9 && error.translation().norm() < .025 &&
                    gtsam::Rot3::Logmap(error.rotation()).norm() < .005,
                "asynchronous metric pose mismatch");
        ++frame;
    }
    require(frame == 7, "prediction leaked into main trajectory");
}
} // namespace
int main() {
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir =
        std::filesystem::temp_directory_path() / ("tracking-two-stage-test-" + std::to_string(unique));
    std::filesystem::create_directory(dir);
    try {
        check_window(dir);
        std::filesystem::remove_all(dir);
    } catch (const std::exception &e) {
        std::cerr << e.what() << " (" << dir << ")\n";
        return 1;
    }
}
