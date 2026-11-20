#include "tracking/two_stage.hpp"
#include <yaml-cpp/yaml.h>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace tracking;
int main(int argc, char **argv) {
 try {
    std::filesystem::path directory, out;
    int end = 0;
    Options options;
    ScanOptions scan;
    bool explicit_joint_heading = false;
    options.pnp_window_fallback = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::cout << "tracking_cli --dataset-dir DIR --end N --out NEW_DIR [--mode two-stage]\n"
                      << "  --map-radius METRES (25 by default, 0 uses last four registered scans)\n"
                      << "  --map-startup anchor|rolling4 (positive radius, default anchor)\n"
                      << "  --scan-solver projected|joint --pnp-guide-car-filter 0|1\n"
                      << "  --yaw-target visual|pnp (joint solver, default pnp)\n"
                      << "  --window 5 --pnp-window-fallback 1 --max-features N --seed N\n";
            return 0;
        }
        if (++i >= argc) throw std::invalid_argument("missing value for " + a);
        const std::string v = argv[i];
        if (a == "--dataset-dir") directory = v;
        else if (a == "--out") out = v;
        else if (a == "--end") end = std::stoi(v);
        else if (a == "--seed") options.seed = std::stoul(v);
        else if (a == "--max-features") options.max_features = std::stoi(v);
        else if (a == "--map-radius") scan.map_radius = std::stod(v);
        else if (a == "--map-startup" && (v == "anchor" || v == "rolling4")) scan.rolling_startup = v == "rolling4";
        else if (a == "--yaw-target" && (v == "visual" || v == "pnp")) {
            scan.pnp_heading = v == "pnp";
            explicit_joint_heading = true;
        }
        else if (a == "--scan-solver" && (v == "projected" || v == "joint")) scan.projected = v == "projected";
        else if (a == "--pnp-guide-car-filter" && (v == "0" || v == "1")) options.pnp_guide_car_filter = v == "1";
        else if ((a == "--window" && v == "5") || (a == "--pnp-window-fallback" && v == "1") ||
                 (a == "--mode" && v == "two-stage")) continue;
        else throw std::invalid_argument("unsupported option or value: " + a + " " + v);
    }
    if (end < 2 || directory.empty() || out.empty() || options.max_features < 16 ||
        !std::isfinite(scan.map_radius) || scan.map_radius < 0.)
        throw std::invalid_argument("invalid data, frame count, feature budget or map radius");
    if (scan.projected && explicit_joint_heading)
        throw std::invalid_argument("--yaw-target requires --scan-solver joint");
    const auto data = load_dataset(directory, end);
    if (!std::filesystem::create_directories(out))
        throw std::invalid_argument("output must be a new directory");
    cv::setNumThreads(1);
    YAML::Node manifest;
    manifest["schema"] = 2;
    manifest["mode"] = "two-stage";
    manifest["dataset"] = data.directory.string();
    manifest["end"] = end;
    manifest["window"] = options.window;
    manifest["seed"] = options.seed;
    manifest["max_features"] = options.max_features;
    manifest["pnp_window_fallback"] = true;
    manifest["pnp_guide_car_filter"] = options.pnp_guide_car_filter;
    manifest["map_radius_m"] = scan.map_radius;
    if (scan.map_radius > 0. && scan.rolling_startup)
        manifest["map_startup_registered_window"] = ScanOptions::startup_scans;
    manifest["scan_solver"] = scan.projected ? "projected" : "joint";
    if (!scan.projected) manifest["yaw_target"] = scan.pnp_heading ? "pnp" : "visual";
    manifest["gt_read"] = false;
    manifest["coordinates"] = "image-time T_world_body, frame 0 identity, metres, xyzw";
    std::ofstream(out/"manifest.yaml") << manifest << '\n';
    auto frontend = build_frontend(data, options, false, true);
    write_tum(out/"initial.tum", data, frontend.initial);
    if(options.pnp_guide_car_filter) {
        std::ofstream masks(out/"guide_car.csv");
        masks<<"frame,count,raw_ids\n";
        for(std::size_t i=0;i<frontend.packets.size();++i) {
            const auto& ids=frontend.packets[i].pnp_excluded_ids;
            masks<<i<<','<<ids.size()<<',';
            for(std::size_t j=0;j<ids.size();++j) masks<<(j?" ":"")<<ids[j];
            masks<<'\n';
        }
    }
    std::ofstream pixels(out/"pixels.csv"),front(out/"frontend.csv");
    pixels<<"track,frame,u,v\n"<<std::setprecision(17);
    for(const auto& t:frontend.tracks)for(const auto& p:t.pixels)pixels<<t.id<<','<<p.frame<<','<<p.uv.x()<<','<<p.uv.y()<<'\n';
    front<<"frame,initialized,pnp_inliers,tracked,direct_time_supported,direct_projected,direct_associated,direct_candidates,history_candidates,used_history\n";
    for(std::size_t i=0;i<frontend.initial.size();++i) {
        const auto& s=frontend.pnp_stats[i];
        front<<i<<','<<frontend.initialized[i]<<','<<frontend.pnp_inliers[i]<<','<<s.tracked<<','
             <<s.direct.time_supported<<','<<s.direct.projected<<','<<s.direct.associated<<','<<s.direct_candidates<<','
             <<s.history_candidates<<','<<s.used_history<<'\n';
    }
    return run_two_stage(data, frontend, out, scan);
 } catch (const std::exception &error) {
    std::cerr << "tracking: " << error.what() << '\n';
    return 2;
 }
}
