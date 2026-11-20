#include "tracking/two_stage.hpp"
#include <yaml-cpp/yaml.h>
#include <algorithm>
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
void check_yaw_geometry() {
    double reference, yaw;
    Eigen::Vector3d jac;
    const auto previous = gtsam::Rot3::RzRyRx(.4,-.15,.9);
    const auto current = previous.compose(gtsam::Rot3::RzRyRx(.02,.3,3.13));
    require(scan_yaw::heading(previous,current,yaw,jac), "observable Euler heading");
    for(int axis=0;axis<3;++axis) {
        double trial; Eigen::Vector3d unused;
        const auto perturbed=gtsam::Rot3::Expmap(1e-6*Eigen::Vector3d::Unit(axis)).compose(current);
        scan_yaw::heading(previous,perturbed,trial,unused);
        require(std::abs((trial-yaw)/1e-6-jac[axis]) < 1e-5, "world-left yaw derivative");
    }
    const Eigen::Vector3d z=Eigen::Vector3d::UnitZ();
    Mat6 h=Mat6::Identity();
    require(std::abs(scan_yaw::conditional_ratio(h,z,gtsam::Rot3(),reference)-1.) < 1e-10,
            "isotropic scan must retain its heading");
    // Yaw and lateral translation have identical scan columns.
    h(2,4)=h(4,2)=1.;
    require(scan_yaw::conditional_ratio(h,z,gtsam::Rot3(),reference)==0.,
            "free translation must remove spurious yaw information");
    h(2,4)=h(4,2)=.9;
    require(std::abs(scan_yaw::conditional_ratio(h,z,gtsam::Rot3(),reference)-.19)<1e-10,
            "conditional yaw curvature equals the Schur complement");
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
    ScanOptions rolling;
    rolling.rolling_startup = true;
    require(run_two_stage(data, front, out, rolling) == 3, "final empty scan must be diagnostic only");
    const auto s = YAML::LoadFile((out / "summary.yaml").string());
    require(s["exported_frames"].as<int>() == 7, "valid scans must register with and without XY");
    require(s["map_startup_end_frame"].as<int>() == 6,
            "switch at the first registered keyframe motion from the anchor");
    require(s["visual_xy_frames"].as<int>() == 4 && s["visual_plane_refined_frames"].as<int>() == 4,
            "bidirectional reprojection and plane refinement must pass on observed pairs only");
    std::ifstream stats(out / "two_stage.csv");
    std::string row;
    std::getline(stats, row);
    while (std::getline(stats, row)) {
        const auto v = fields(row);
        int i = std::stoi(v[0]);
        require(std::stoi(v[9]) <= 4 && std::stoi(v[10]) == std::min(i, 4),
                "roll the registered startup window through the first keyframe");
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
    // A small patch still supplies image depths, but has too few scan voxels to register.
    Frontend patch = front;
    for (int i : {2, 3, 5}) {
        auto &points = patch.packets[i].points;
        points.erase(std::remove_if(points.begin(), points.end(), [](const RawPoint &p) {
            return std::abs(p.xyz.x()) > 4. || std::abs(p.xyz.y()) > 3.;
        }), points.end());
    }
    const auto visual_recovery = out / "visual_recovery";
    std::filesystem::create_directory(visual_recovery);
    require(run_two_stage(data, patch, visual_recovery, rolling) == 3, "sparse scans must be rejected");
    std::ifstream patch_stats(visual_recovery / "two_stage.csv");
    std::getline(patch_stats, row);
    for (int i = 1; i < 8; ++i) {
        require(bool(std::getline(patch_stats, row)), "missing recovery status");
        const auto v = fields(row);
        require((v[12] == "registered") == (i == 1 || i == 4 || i == 6), "unexpected scan recovery");
        require(v.back() == (i == 4 ? "1" : "0"), "only the first recovery after consecutive rejections uses visual rotation");
    }
    // A single horizontal surface supplies roll and pitch, with free yaw.
    for (auto &packet : front.packets)
        if (!packet.points.empty()) packet.points.resize(131 * 101);
    const auto flat=out/"flat";
    std::filesystem::create_directory(flat);
    require(run_two_stage(data,front,flat)==3, "empty end scan stays unavailable");
    // The joint yaw measurement must leave the full visual estimator unchanged.
    ScanOptions joint;
    joint.projected = false;
    const auto alternative = out/"joint_heading";
    std::filesystem::create_directory(alternative);
    require(run_two_stage(data,front,alternative,joint)==3, "joint heading must respect the missing final scan");
    std::ifstream before(flat/"visual_trajectory.tum"), after(alternative/"visual_trajectory.tum");
    std::string other;
    while (std::getline(before,row))
        require(bool(std::getline(after,other)) && row==other, "heading choice changed the full visual fit");
    require(!std::getline(after,other), "visual trajectory length changed");
    std::ifstream scan_log(alternative/"scan_attempts.csv");
    std::getline(scan_log,row);
    bool used = false;
    while (std::getline(scan_log,row)) {
        const auto v = fields(row);
        used |= v.back()=="pnp";
        if (v[0]=="2" || v[0]=="3" || v[0]=="7")
            require(v.back()=="inactive", "unobserved yaw supplied a measurement");
    }
    require(used, "flat ground must activate the joint heading measurement");
    // Four consecutive empty scans must not expire the registered map. With
    // no visual seeds a flat map can update height and tilt only.
    Dataset stationary = data;
    Frontend gap;
    gap.packets.resize(8);
    gap.initial.resize(8);
    gap.initialized.assign(8,false);
    gap.pnp_stats.resize(8);
    for (int i : {0,1,6,7}) gap.packets[i] = front.packets[0];
    const auto recovery = out/"recovery";
    std::filesystem::create_directory(recovery);
    ScanOptions options;
    options.map_radius = 0.;
    require(run_two_stage(stationary,gap,recovery,options)==3,"missing scans must be omitted");
    std::ifstream status(recovery/"status.csv");
    std::ifstream gap_stats(recovery/"two_stage.csv");
    std::getline(gap_stats, row);
    std::getline(status,row);
    for (int i=0;i<8;++i) {
        require(bool(std::getline(status,row)), "missing status");
        if (i>=2 && i<=5) require(fields(row)[1]=="unavailable", "empty scan registered");
        if (i>=6) require(fields(row)[1]=="registered", "recovery lost the last valid map");
        if (i > 0) {
            require(bool(std::getline(gap_stats, row)) && fields(row).back() == "0",
                    "a recovery without measured visual motion must keep the scan increment");
        }
    }
    std::ifstream states(recovery/"trajectory.tum");
    double t,x,y,z,qx,qy,qz,qw;
    while (states>>t>>x>>y>>z>>qx>>qy>>qz>>qw)
        require(std::hypot(x,y)<1e-6 && std::abs(qz)<1e-6,
                "a flat map must retain the horizontal prediction");
}

} // namespace
int main() {
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir =
        std::filesystem::temp_directory_path() / ("tracking-two-stage-test-" + std::to_string(unique));
    std::filesystem::create_directory(dir);
    try {
        check_yaw_geometry();
        check_window(dir);
        std::filesystem::remove_all(dir);
    } catch (const std::exception &e) {
        std::cerr << e.what() << " (" << dir << ")\n";
        return 1;
    }
}
