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
    // A single horizontal surface supplies roll and pitch, with free yaw.
    for (auto &packet : front.packets)
        if (!packet.points.empty()) packet.points.resize(131 * 101);
    const auto flat=out/"flat";
    std::filesystem::create_directory(flat);
    require(run_two_stage(data,front,flat,true)==3, "empty end scan stays unavailable");
    std::ifstream attempts(flat/"scan_attempts.csv");
    std::getline(attempts,row);
    bool active=false;
    while(std::getline(attempts,row)) {
        const auto v=fields(row);
        const int i=std::stoi(v[0]);
        const double info=std::stod(v[8]);
        if (!front.initialized[i]) require(info==0., "a prediction cannot enable visual yaw");
        active=active || info>0.;
    }
    require(active,"observed motion on a horizontal plane must enable visual yaw");
}

void check_gap_retry(const std::filesystem::path &root, int gap_us, bool initialized,
                     bool valid_pnp_seed, bool expect_retry) {
    Dataset data;
    data.pairs = {{0,0,0},{1,gap_us,gap_us}};
    data.calibration.K << 320,0,320,0,320,200,0,0,1;
    Frontend front;
    const Pose step(gtsam::Rot3(), Eigen::Vector3d(0,0,2.5));
    front.initial = {Pose(),valid_pnp_seed ? step : Pose()};
    front.initialized = {true,initialized};
    front.pnp_stats.resize(2);
    front.packets.resize(2);
    // The two planes do not overlap from the constant-pose prediction. The
    // PnP seed places them at the same height; there are no visual XY rows.
    for (int x=-55; x<=55; ++x)
        for (int y=-45; y<=45; ++y) {
            const Eigen::Vector3d p(.25*x,.25*y,7.);
            const auto id=front.packets[0].points.size();
            front.packets[0].points.push_back({id,p});
            front.packets[1].points.push_back({id,step.transformTo(p)});
        }
    const bool accepted=expect_retry && valid_pnp_seed;
    require(run_two_stage(data,front,root,true,true)==(accepted ? 0 : 3),
            "only a verified second registration may export a long-gap pose");
    std::ifstream attempts(root/"scan_attempts.csv");
    std::string row;
    std::getline(attempts,row);
    std::getline(attempts,row);
    require(fields(row).back()=="prediction" && fields(row)[2]=="0","prediction must be tried first");
    require(bool(std::getline(attempts,row))==expect_retry,"unexpected PnP retry count");
    if (expect_retry) {
        const auto v=fields(row);
        require(v.back()=="metric_pnp" && std::stod(v[8])==0. && (v[2]=="1")==accepted,
                "PnP retry seeds scan geometry without enabling a visual factor");
    }
}
void check_tilt_retry(const std::filesystem::path &dir, bool supply_cloud) {
    Dataset data;
    data.pairs={{0,0,0},{1,500000,500000},{2,4500000,4500000}};
    data.calibration.body_lidar=Pose(gtsam::Rot3::Rz(.2),Eigen::Vector3d(.35,.1,.25));
    Frontend front;
    front.initial.resize(3); front.initialized={true,false,false};
    front.pnp_stats.resize(3); front.packets.resize(3);
    // The second scan pitches 2 degrees. Four seconds later the pitch is 3
    // degrees, while constant angular velocity predicts 18 degrees.
    for(int i=0;i<3;++i) {
        if(i==2 && !supply_cloud) continue;
        const Pose body(gtsam::Rot3::Ry((i==0 ? 0. : i==1 ? 2. : 3.)*M_PI/180.),Eigen::Vector3d::Zero());
        const Pose sensor=body.compose(data.calibration.body_lidar);
        for(int x=-55;x<=55;++x) for(int y=-45;y<=45;++y) {
            const Eigen::Vector3d p(.25*x,.25*y,7.);
            auto& points=front.packets[i].points;
            points.push_back({points.size(),sensor.transformTo(p)});
        }
    }
    const int rc=run_two_stage(data,front,dir,true,true,true);
    require(rc==(supply_cloud ? 0 : 3),"tilt seed requires an accepted scan fit");
    std::ifstream attempts(dir/"scan_attempts.csv");
    std::string row; bool tried=false, rejected=false;
    while(std::getline(attempts,row)) {
        const auto v=fields(row);
        if(v[0]!="2") continue;
        if(v.back()=="prediction") rejected=v[2]=="0";
        if(v.back()=="previous_tilt") {
            tried=true;
            require(rejected && (v[2]=="1")==supply_cloud && std::stod(v[8])==0.,
                    "recovery must use scan evidence only, after rejection");
        }
    }
    require(tried,"missing independent tilt retry when PnP is unavailable");
    if(supply_cloud) {
        std::ifstream estimates(dir/"trajectory.tum");
        double stamp,x,y,z,qx,qy,qz,qw;
        bool recovered=false;
        while(estimates>>stamp>>x>>y>>z>>qx>>qy>>qz>>qw) if(stamp==4.5) {
            const auto rotation=gtsam::Rot3::Quaternion(qw,qx,qy,qz);
            recovered=std::abs(rotation.pitch()*180./M_PI-3.)<.15;
        }
        require(recovered,"ICP must recover measured pitch, not freeze the previous orientation");
    }
}
void check_tilt_height_fit(const std::filesystem::path &dir) {
    Dataset data;
    data.pairs = {{0,0,0},{1,500000,500000},{2,3000000,3000000}};
    const Pose ext(gtsam::Rot3::Rz(.2),Eigen::Vector3d(.65,-.25,.35));
    data.calibration.body_lidar = ext;
    const Pose previous(gtsam::Rot3::Ry(.009),Eigen::Vector3d::Zero());
    const Pose current = previous.compose(Pose(gtsam::Rot3::RzRyRx(.008,.012,.12),
                                               Eigen::Vector3d(0.,0.,.025)));
    Frontend front;
    front.initial.resize(3);
    front.initialized = {true,false,false};
    front.pnp_stats.resize(3);
    for (const auto &body : {Pose(),previous,current}) {
        const Pose sensor = body.compose(ext);
        auto &packet = front.packets.emplace_back();
        auto surface = [&](double x,double y,double z) {
            packet.points.push_back({packet.points.size(),sensor.transformTo(Eigen::Vector3d(x,y,z))});
        };
        for (int x=-65; x<=65; ++x)
            for (int y=-45; y<=45; ++y)
                surface(.22*x,.22*y,-1.3);
        // A short vertical wall makes a large heading update observable.
        for (int x=-20; x<=20; ++x)
            for (int z=0; z<=15; ++z)
                surface(.22*x,6.,.22*z);
    }
    require(run_two_stage(data,front,dir,true,true,true,true)==0,"partial fit must recover the gap");
    std::ifstream attempts(dir/"scan_attempts.csv");
    std::string row;
    bool rejected=false, recovered=false;
    while (std::getline(attempts,row)) {
        const auto v=fields(row);
        if (v[0]!="2") continue;
        if (v.back()=="previous_tilt") rejected=v[3]=="oversize_step";
        if (v.back()=="previous_tilt_height_fit") recovered=rejected && v[2]=="1";
    }
    require(recovered,"partial fit must follow oversized tilt retry");
    std::ifstream estimates(dir/"trajectory.tum");
    double t,x,y,z,qx,qy,qz,qw;
    std::vector<Pose> poses;
    while (estimates>>t>>x>>y>>z>>qx>>qy>>qz>>qw)
        poses.emplace_back(gtsam::Rot3::Quaternion(qw,qx,qy,qz),Eigen::Vector3d(x,y,z));
    // Synchronous scans, 5x extrapolation of the previous lidar increment.
    const Pose lidar1=poses[1].compose(ext);
    const Pose prediction=lidar1.compose(Pose::Expmap(5.*Pose::Logmap(ext.between(lidar1)))).compose(ext.inverse());
    const Pose seed=poses[1].between(prediction), fitted=poses[1].between(poses[2]);
    require(std::abs(seed.rotation().yaw()-fitted.rotation().yaw())<1e-7 &&
            (seed.translation()-fitted.translation()).head<2>().norm()<1e-7,
            "partial fit must preserve predicted body heading and horizontal origin with a lever arm");
    const auto expected=previous.between(current);
    // Horizontal motion along the wall is weakly constrained. At fixed X/Y
    // on a pitched body the horizontal ground measures world vertical height.
    const double ground_height=(poses[1].rotation()*fitted.translation()).z();
    require((fitted.rotation().rpy()-expected.rotation().rpy()).head<2>().norm()<.004 &&
            std::abs(ground_height-(current.translation()-previous.translation()).z())<.01,
            "ground planes must recover tilt and height");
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
        std::filesystem::create_directory(dir/"tilt_height");
        check_tilt_height_fit(dir/"tilt_height");
        for (const char *name : {"gap","short","missing","bad"})
            std::filesystem::create_directory(dir/name);
        check_gap_retry(dir/"gap",2000000,true,true,true);
        check_gap_retry(dir/"short",1000000,true,true,false);
        check_gap_retry(dir/"missing",2000000,false,true,false);
        check_gap_retry(dir/"bad",2000000,true,false,true);
        for(bool cloud:{false,true}) {
            const auto trial=dir/(cloud ? "tilt" : "tilt_no_cloud");
            std::filesystem::create_directory(trial);
            check_tilt_retry(trial,cloud);
        }
        std::filesystem::remove_all(dir);
    } catch (const std::exception &e) {
        std::cerr << e.what() << " (" << dir << ")\n";
        return 1;
    }
}
