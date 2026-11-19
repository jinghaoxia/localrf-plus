#include <algorithm>
#include "tracking/core.hpp"
#include "tracking/two_stage.hpp"
#include <yaml-cpp/yaml.h>
#include <Eigen/Eigenvalues>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>

using namespace tracking;
namespace {
YAML::Node vector_node(const Eigen::VectorXd& values) {
    YAML::Node n(YAML::NodeType::Sequence);for(double x:values) n.push_back(x);return n;
}
YAML::Node pose_node(const Pose& pose) {
    YAML::Node n;for(int r=0;r<4;++r)for(int c=0;c<4;++c)n.push_back(pose.matrix()(r,c));return n;
}
YAML::Node matrix_node(const Eigen::MatrixXd& values) {
    YAML::Node n(YAML::NodeType::Sequence);
    for(int r=0;r<values.rows();++r) {
        YAML::Node row(YAML::NodeType::Sequence);
        for(int c=0;c<values.cols();++c)row.push_back(values(r,c));
        n.push_back(row);
    }
    return n;
}
YAML::Node support_node(const TimeSupport& support) {
    YAML::Node n;n["a"]=support.a;n["b"]=support.b;n["alpha"]=support.alpha;
    n["extrapolated"]=support.extrapolated;return n;
}
void matrix_file(const std::filesystem::path& path,const Eigen::MatrixXd& matrix) {
    std::ofstream out(path);out<<std::setprecision(17);
    for(int r=0;r<matrix.rows();++r){for(int c=0;c<matrix.cols();++c){if(c)out<<',';out<<matrix(r,c);}out<<'\n';}
}
void yaml_file(const std::filesystem::path& path,const YAML::Node& node) {
    std::ofstream out(path);if(!out)throw std::runtime_error("cannot write output");out<<node<<'\n';
}
void help() {
    std::cout<<"Visual + directional ICP factor-graph tracking (algorithm validation)\n"
      "tracking_cli --dataset-dir DIR --end N --out NEW_DIR [--mode directional|plain|two-stage]\n"
      "  two-stage: five frames, cached PnP, bidirectional pixels + window planes, then scan planes + body XY.\n"
      "  [--weak-scan-visual-yaw 0|1] Two-stage only: add visual yaw in weak scan geometry (default 0).\n"
      "  [--pnp-guide-car-filter 0|1] Two-stage only: exclude guide-car candidates from metric PnP (default 0).\n"
      "  [--gap-tilt-retry 0|1] Retry a rejected long-gap scan from the last registered body tilt (default 0).\n"
      "  [--gap-tilt-height-fit 0|1] Retry an oversized previous-tilt fit using only roll, pitch and height (default 0).\n"
      "  [--gap-pnp-retry 0|1] Two-stage only: retry a rejected long-gap scan from metric PnP (default 0).\n"
      "  [--scans 0|1] [--ranges 0|1] [--window 5] [--iterations 30] [--outer-iterations 2]\n"
      "  [--visual-motion raw|full|translation|xy]  Default raw jointly relinearizes V/R/ICP.\n"
      "  [--pnp-window-fallback 0|1|2]  0=off, 1=cached metric points, 2=rebuild with window poses.\n"
      "  [--refresh-ranges 0|1]  Default 1; refresh R between raw joint solves.\n"
      "  [--scan-variance-floor 0.04]  Zero tests empirical ICP uncertainty without a fixed ceiling.\n"
      "  [--scan-front-filter 0|1]  Dataset-specific body-frame foreground-box ablation.\n"
      "  [--scan-spatial-groups 0|1]  Diagnose contiguous-region instead of interleaved leaveout.\n"
      "  [--max-features 600] [--max-tracks 400] [--start-extrapolation 0|1]\n"
      "  [--step-scale 1] [--step-reference previous/windows.yaml] [--seed 71]\n"
      "  [--single-window-start B]  Diagnose only [B,end), with common frontend initialization.\n"
      "  [--scan-only 0|1]  Omit final visual factor; same visual-range initialization remains.\n"
      "Input scans must be upstream-deskewed to lidar_utc_us. No GT is read.\n";
}
}
int main(int argc,char** argv) {
 try {
    std::filesystem::path directory,out,step_reference;std::size_t end=0;int single_window=-1;Options options;
    bool scan_only=false,rebuild_pnp=false,two_stage=false,visual_yaw=false,gap_pnp_retry=false,gap_tilt_retry=false,gap_tilt_height_fit=false;
    std::set<std::string> supplied;
    for(int i=1;i<argc;++i) {
        std::string a=argv[i];if(a=="--help"){help();return 0;}
        if(i+1>=argc)throw std::invalid_argument("missing value for "+a);
        std::string v=argv[++i];supplied.insert(a);
        if(a=="--dataset-dir")directory=v;else if(a=="--out")out=v;
        else if(a=="--end")end=std::stoul(v);
        else if(a=="--window")options.window=std::stoi(v);
        else if(a=="--iterations")options.iterations=std::stoi(v);
        else if(a=="--outer-iterations")options.outer_iterations=std::stoi(v);
        else if(a=="--max-features")options.max_features=std::stoi(v);
        else if(a=="--max-tracks")options.max_tracks=std::stoi(v);
        else if(a=="--seed")options.seed=std::stoul(v);
        else if(a=="--scan-variance-floor")options.scan_variance_floor=std::stod(v);
        else if(a=="--visual-motion") {if(v!="full"&&v!="translation"&&v!="xy"&&v!="raw")throw std::invalid_argument("unknown visual motion mode");options.visual_motion=v;}
        else if(a=="--mode") {two_stage=v=="two-stage";if(!two_stage&&v!="directional"&&v!="plain")throw std::invalid_argument("unknown mode");options.directional=v=="directional";}
        else if(a=="--weak-scan-visual-yaw" || a=="--gap-pnp-retry" || a=="--gap-tilt-retry" || a=="--gap-tilt-height-fit" || a=="--pnp-guide-car-filter") {
            if(v!="0"&&v!="1")throw std::invalid_argument(a+" must be 0 or 1");
            if(a=="--weak-scan-visual-yaw") visual_yaw=v=="1";
            else if(a=="--pnp-guide-car-filter") options.pnp_guide_car_filter=v=="1";
            else if(a=="--gap-tilt-retry") gap_tilt_retry=v=="1";
            else if(a=="--gap-tilt-height-fit") gap_tilt_height_fit=v=="1";
            else gap_pnp_retry=v=="1";
        } else if(a=="--pnp-window-fallback") {
            if(v!="0" && v!="1" && v!="2") throw std::invalid_argument("PnP window fallback must be 0, 1 or 2");
            options.pnp_window_fallback=v!="0";rebuild_pnp=v=="2";
        }
        else if(a=="--scans"||a=="--ranges"||a=="--start-extrapolation"||a=="--scan-only"||a=="--refresh-ranges"||a=="--scan-front-filter"||a=="--scan-spatial-groups") {
            if(v!="0"&&v!="1")throw std::invalid_argument("boolean must be 0 or 1");
            if(a=="--scans")options.use_scans=v=="1";else if(a=="--ranges")options.use_ranges=v=="1";
            else if(a=="--scan-only")scan_only=v=="1";
            else if(a=="--refresh-ranges")options.refresh_range_associations=v=="1";
            else if(a=="--scan-front-filter")options.scan_front_filter=v=="1";
            else if(a=="--scan-spatial-groups")options.scan_spatial_groups=v=="1";
            else options.allow_start_extrapolation=v=="1";
        } else if(a=="--step-scale")options.uniform_step_scale=std::stod(v);
        else if(a=="--step-reference")step_reference=v;
        else if(a=="--single-window-start")single_window=std::stoi(v);
        else throw std::invalid_argument("unknown option "+a);
    }
    if(directory.empty()||out.empty()||end<2||options.window<2||options.outer_iterations<1||
       options.max_features<16||options.max_tracks<8)throw std::invalid_argument("invalid or missing arguments");
    if(single_window>=0&&(end<static_cast<std::size_t>(single_window+2)||end-single_window>8))
        throw std::invalid_argument("single-window diagnosis requires 2 to 8 frames");
    if(two_stage) {
        const std::set<std::string> allowed={"--mode","--dataset-dir","--out","--end","--window","--pnp-window-fallback","--max-features","--seed","--weak-scan-visual-yaw","--gap-pnp-retry","--pnp-guide-car-filter","--gap-tilt-retry","--gap-tilt-height-fit"};
        for(const auto& name:supplied) if(!allowed.count(name))
            throw std::invalid_argument("unsupported two-stage option: "+name);
        if(options.window!=5 || (supplied.count("--pnp-window-fallback") && (!options.pnp_window_fallback || rebuild_pnp)))
            throw std::invalid_argument("two-stage uses a five-frame window and cached PnP (mode 1)");
        if(gap_tilt_height_fit && !gap_tilt_retry)
            throw std::invalid_argument("--gap-tilt-height-fit requires --gap-tilt-retry 1");
        options.pnp_window_fallback=true;
    } else if(supplied.count("--weak-scan-visual-yaw") || supplied.count("--gap-pnp-retry") || supplied.count("--pnp-guide-car-filter") || supplied.count("--gap-tilt-retry") || supplied.count("--gap-tilt-height-fit"))
        throw std::invalid_argument("selected option requires two-stage mode");
    if(scan_only)options.use_scans=true;
    if(options.scan_variance_floor<0.||!std::isfinite(options.scan_variance_floor))throw std::invalid_argument("invalid scan variance floor");
    const bool refresh=options.refresh_range_associations&&options.visual_motion=="raw"&&!scan_only;
    if(std::filesystem::exists(out))throw std::invalid_argument("output must be a new directory");
    auto data=load_dataset(directory,end);cv::setNumThreads(1);cv::setRNGSeed(options.seed);
    YAML::Node reference;if(!step_reference.empty())reference=YAML::LoadFile(step_reference.string());
    std::filesystem::create_directories(out);
    const auto start=std::chrono::steady_clock::now();
    YAML::Node manifest;manifest["schema"]=5;manifest["dataset"]=std::filesystem::absolute(directory).string();
    manifest["end"]=end;manifest["window"]=options.window;manifest["seed"]=options.seed;
    manifest["single_window_start"]=single_window;
    manifest["scans"]=options.use_scans;manifest["ranges"]=options.use_ranges;
    manifest["scan_only"]=scan_only;manifest["pnp_window_fallback"]=options.pnp_window_fallback;
    if(rebuild_pnp) manifest["pnp_history_geometry"]="window_rebuilt";
    manifest["mode"]=options.directional?"directional":"plain";
    manifest["iterations"]=options.iterations;manifest["outer_iterations"]=options.outer_iterations;
    manifest["max_features"]=options.max_features;manifest["max_tracks"]=options.max_tracks;
    manifest["rotation_scale_rad"]=options.rotation_scale;manifest["translation_scale_m"]=options.translation_scale;
    manifest["rank_absolute"]=options.rank_absolute;manifest["rank_relative"]=options.rank_relative;
    manifest["pixel_sigma"]=options.pixel_sigma;manifest["range_floor_m"]=options.range_floor;
    manifest["association_radius_px"]=options.association_radius_px;manifest["max_time_gap_s"]=options.max_time_gap;
    manifest["start_extrapolation"]=options.allow_start_extrapolation;manifest["step_scale"]=options.uniform_step_scale;
    manifest["step_reference"]=step_reference.string();manifest["gt_read"]=false;
    manifest["scan_time_contract"]="upstream deskewed to lidar_utc_us; no repeated deskew";
    manifest["coordinates"]="image-time T_world_body, original frame 0 identity, meters, xyzw; timestamps relative to calibration origin";
    manifest["factor_structure"]=options.visual_motion=="raw"?"raw V/R + direct ICP; outer observation reassociation":"compressed visual motion + direct ICP";
    manifest["refresh_ranges"]=refresh;manifest["scan_variance_floor"]=options.scan_variance_floor;
    manifest["scan_front_filter"]=options.scan_front_filter;
    manifest["scan_spatial_groups"]=options.scan_spatial_groups;
    manifest["visual_motion"]=options.visual_motion;manifest["visual_source_iterations"]=options.iterations;
    manifest["acceptance_cost"]="fixed IRLS weights and source residual-space filter per iteration; relinearized after acceptance";
    manifest["information"]="conditional observation information, no LM damping/prior; not calibrated global covariance";
    manifest["initial_trajectory"]="includes numerical predictions for failed PnP; see frontend.csv; initialization failure alone does not veto available observation factors; support is checked by the graph";
    if(two_stage) {
        YAML::Node stage;
        for(const char* key:{"dataset","end","window","seed","max_features","gt_read","pnp_window_fallback","scan_time_contract","coordinates"})
            stage[key]=YAML::Clone(manifest[key]);
        stage["schema"]=1;stage["mode"]="two-stage";
        if (options.pnp_guide_car_filter) stage["pnp_guide_car_filter"]=true;
        if (gap_tilt_height_fit) stage["gap_tilt_height_fit"]=true;
        if (gap_tilt_retry) stage["gap_tilt_retry"]=true;
        if (gap_pnp_retry) stage["gap_pnp_retry"]=true;
        if (visual_yaw) {
            stage["weak_scan_visual_yaw"]=true;
            stage["scan_yaw_weak_ratio"]=scan_yaw::weak_ratio;
            stage["visual_yaw_information_ratio"]=scan_yaw::visual_ratio;
        }
        stage["history_max_previous_frames"]=4;
        stage["visual_plane_min_pairs"]=150;stage["scan_plane_min_pairs"]=400;
        stage["scan_min_inlier_ratio"]=.65;stage["scan_max_rmse_m"]=.15;
        stage["timing"]="one inter-sensor-time transform per deskewed scan using the adjacent SE(3) increment";
        yaml_file(out/"manifest.yaml",stage);
    } else yaml_file(out/"manifest.yaml",manifest);
    auto frontend=build_frontend(data,options,rebuild_pnp);write_tum(out/"initial.tum",data,frontend.initial);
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
    if(two_stage) return run_two_stage(data,frontend,out,visual_yaw,gap_pnp_retry,gap_tilt_retry,gap_tilt_height_fit);
    std::ofstream ranges(out/"ranges.csv");
    ranges<<"window_end,outer,track,frame,scan,raw_id,x,y,z,range,sigma,pixel_distance,spread,neighbors,a,b,alpha\n"<<std::setprecision(17);
    auto poses=frontend.initial;std::vector<std::string> status(end,"unavailable");status[0]="anchor";
    std::vector<bool> history(end,false);history[0]=true;
    std::ofstream window_log(out/"windows.yaml");
    if(!window_log)throw std::runtime_error("cannot open window report");
    std::ofstream pnp_report;
    if(rebuild_pnp) {
        pnp_report.open(out/"window_pnp.csv");
        if(!pnp_report) throw std::runtime_error("cannot write window PnP report");
        pnp_report<<"frame,candidates,admitted,inliers,initialized,delta_translation_m,delta_rotation_rad\n"<<std::setprecision(17);
    }
    auto entry_initialized=frontend.initialized;
    int accepted_windows=0,full_windows=0;
    for(int stop=single_window>=0?static_cast<int>(end):2;stop<=static_cast<int>(end);++stop) {
        const int begin=single_window>=0?single_window:std::max(0,stop-options.window);
        poses[stop-1]=poses[stop-2].compose(frontend.initial[stop-2].between(frontend.initial[stop-1]));
        if(rebuild_pnp && !frontend.pnp_stats[stop-1].direct.time_supported) {
            const int frame=stop-1;
            const auto& matches=frontend.history_matches[frame];
            std::vector<cv::Point3d> objects;
            std::vector<cv::Point2d> images;
            for(const auto& match:matches) {
                const auto point=rebuild_history_point(match.range,poses,begin,frame,data.calibration,options);
                if(!point) continue;
                objects.emplace_back(point->x(),point->y(),point->z());
                images.push_back(match.current_pixel);
            }
            const double dt=(data.pairs[frame].camera_us-data.pairs[frame-1].camera_us)*1e-6;
            const auto fit=fit_metric_pnp(objects,images,data.calibration,poses[frame-1],dt);
            entry_initialized[frame]=fit.has_value();
            pnp_report<<frame<<','<<matches.size()<<','<<objects.size()<<','<<(fit?fit->inliers.rows:0)<<','<<bool(fit)<<',';
            if(fit) {
                const auto delta=poses[frame].between(fit->body);
                pnp_report<<delta.translation().norm()<<','<<gtsam::Rot3::Logmap(delta.rotation()).norm();
                poses[frame]=fit->body;
            } else {
                // No metric initialization: propagate only a numerical motion prediction.
                poses[frame]=poses[frame-1];
                if(frame>=2 && entry_initialized[frame-1]) {
                    const double prev_dt=(data.pairs[frame-1].camera_us-data.pairs[frame-2].camera_us)*1e-6;
                    const auto motion=poses[frame-2].between(poses[frame-1]);
                    poses[frame]=poses[frame-1].compose(Pose::Expmap(Pose::Logmap(motion)*(dt/prev_dt)));
                }
                pnp_report<<',';
            }
            pnp_report<<'\n';
        }
        const auto window_input=poses;
        Graph source;source.begin=begin;source.end=stop;source.calibration=data.calibration;source.poses=poses;
        source.landmarks=make_landmarks(data,frontend,poses,begin,stop,options);
        Options visual_options=options;visual_options.use_scans=false;visual_options.directional=true;
        const auto visual=solve(source,visual_options);
        Graph graph=visual.graph;poses=graph.poses;
        const auto motion=condense_visual_motion(visual,options,options.visual_motion=="raw"?"full":options.visual_motion);
        std::set<std::pair<int,std::size_t>> rawids;
        for(const auto& p:visual.graph.landmarks)if(p.range) {
            const auto& r=*p.range;
            if(!rawids.emplace(r.scan,r.raw_id).second)throw std::logic_error("duplicate range raw ID");
            ranges<<stop<<",-1,"<<p.id<<','<<r.frame<<','<<r.scan<<','<<r.raw_id<<','
              <<r.raw_point.x()<<','<<r.raw_point.y()<<','<<r.raw_point.z()<<','<<r.range<<','<<r.sigma<<','
              <<r.pixel_distance<<','<<r.spread<<','<<r.neighbors<<','<<r.support.a<<','<<r.support.b<<','<<r.support.alpha<<'\n';
        }
        const auto source_ranges=rawids.size();
        if(options.visual_motion!="raw"||scan_only)graph.landmarks.clear();
        if(options.visual_motion!="raw"&&!scan_only)graph.motion=motion;
        for(int outer=0;outer<options.outer_iterations;++outer) {
            graph.scans.clear();graph.poses=poses;
            const int changed_ranges=refresh?refresh_ranges(graph,data,frontend,options):0;
            const auto range_count_before=rawids.size();rawids.clear();
            for(const auto& p:graph.landmarks)if(p.range) {
                const auto& r=*p.range;
                if(!rawids.emplace(r.scan,r.raw_id).second)throw std::logic_error("duplicate range after refresh");
                if(refresh)ranges<<stop<<','<<outer<<','<<p.id<<','<<r.frame<<','<<r.scan<<','<<r.raw_id<<','
                    <<r.raw_point.x()<<','<<r.raw_point.y()<<','<<r.raw_point.z()<<','<<r.range<<','<<r.sigma<<','
                    <<r.pixel_distance<<','<<r.spread<<','<<r.neighbors<<','<<r.support.a<<','<<r.support.b<<','<<r.support.alpha<<'\n';
            }
            YAML::Node scan_reports(YAML::NodeType::Sequence);
            YAML::Node missing_scan_pairs(YAML::NodeType::Sequence);
            if(options.use_scans)for(int j=begin;j+1<stop;++j) {
                auto a=time_support(data.pairs,data.pairs[j].lidar_us,begin,stop,options);
                auto b=time_support(data.pairs,data.pairs[j+1].lidar_us,begin,stop,options);
                if(!a||!b) {
                    YAML::Node missed;missed["first"]=j;missed["second"]=j+1;
                    missed["reason"]="missing_real_time_support";missing_scan_pairs.push_back(missed);continue;
                }
                Pose ya=timed_pose(poses,*a).compose(data.calibration.body_lidar);
                Pose yb=timed_pose(poses,*b).compose(data.calibration.body_lidar);
                auto factor=associate_scan(frontend.packets[j].points,frontend.packets[j+1].points,ya.between(yb),options,data.calibration.body_lidar);
                factor.first=j;factor.second=j+1;factor.first_support=*a;factor.second_support=*b;
                YAML::Node sr;sr["first"]=j;sr["second"]=j+1;sr["rank"]=factor.sqrt_information.rows();
                sr["reason"]=factor.reason;sr["pairs"]=factor.pairs;sr["association_cost"]=factor.cost;sr["model"]="direct_point_to_plane";
                sr["geometric_rank"]=factor.geometric_rank;sr["association_consistency"]=factor.association_consistency;
                sr["block_consistency"]=factor.block_consistency;sr["eigenvalues"]=vector_node(factor.eigenvalues);
                sr["group_weights"]=vector_node(factor.group_weights);sr["group_ranks"]=vector_node(factor.group_ranks.cast<double>());
                sr["first_support"]=support_node(*a);sr["second_support"]=support_node(*b);
                sr["association_pose"]=pose_node(factor.reference_pose);
                sr["sqrt_information"]=matrix_node(factor.sqrt_information);
                sr["first_points"]=factor.first_points;sr["second_points"]=factor.second_points;
                sr["initial_support_first"]=factor.initial_support_first;sr["initial_support_second"]=factor.initial_support_second;
                sr["direction_support_rejections"]=factor.direction_support_rejections;
                std::cout<<"scan "<<j<<"->"<<j+1<<" points "<<factor.first_points<<'/'<<factor.second_points
                         <<" initial support "<<factor.initial_support_first<<'/'<<factor.initial_support_second
                         <<" rank "<<factor.sqrt_information.rows()<<" "<<factor.reason<<std::endl;
                scan_reports.push_back(sr);if(factor.sqrt_information.rows())graph.scans.push_back(std::move(factor));
            }
            Options run_options=options;
            if(!step_reference.empty()) {
                bool found=false;
                for(const auto& w:reference)if(w["end"].as<int>()==stop&&w["outer"].as<int>()==outer) {
                    for(const auto& s:w["steps"])run_options.reference_step_norms.push_back(s["step_norm"].as<double>());
                    found=true;break;
                }
                if(!found)throw std::invalid_argument("step reference lacks requested window");
                if(run_options.reference_step_norms.empty())run_options.reference_step_norms.push_back(0.);
                run_options.iterations=std::min(run_options.iterations,static_cast<int>(run_options.reference_step_norms.size()));
            }
            std::cout<<"window ["<<begin<<','<<stop<<") outer "<<outer<<": "<<graph.landmarks.size()
                     <<" raw tracks, "<<(graph.motion?graph.motion->sqrt_information.rows():0)<<" visual motion rows, "<<graph.scans.size()<<" scan constraints"<<std::endl;
            auto result=solve(graph,run_options,{},[&](const StepRecord& s){std::cout<<"  iter "<<s.iteration<<" cost "<<s.cost_after<<" rank "<<s.rank
                         <<" conflicts "<<s.source_conflicts<<" accepted "<<s.accepted<<" rejected "<<s.rejected<<std::endl;});
            YAML::Node report;report["begin"]=begin;report["end"]=stop;report["outer"]=outer;
            report["converged"]=result.converged;report["reason"]=result.reason;
            report["frontend_initialized"]=static_cast<bool>(frontend.initialized[stop-1]);
            if(rebuild_pnp)report["window_initialized"]=static_cast<bool>(entry_initialized[stop-1]);
            report["iterations"]=result.iterations;report["rejected"]=result.rejected;
            report["association_rejections"]=result.association_rejections;
            report["initial_cost"]=result.initial_cost;report["final_cost"]=result.final_cost;
            report["tracks"]=graph.landmarks.size();report["ranges"]=(options.use_ranges&&!graph.landmarks.empty())?rawids.size():0;
            report["range_candidates"]=rawids.size();report["scan_reports"]=scan_reports;
            report["range_owners_changed"]=changed_ranges;report["ranges_before_refresh"]=range_count_before;
            report["visual_motion_rows"]=graph.motion?graph.motion->sqrt_information.rows():0;
            report["visual_motion_association_guards"]=graph.motion?graph.motion->association_guards.size():0;
            report["visual_source"]["reason"]=visual.reason;report["visual_source"]["iterations"]=visual.iterations;
            report["visual_source"]["rank"]=visual.rank;report["visual_source"]["tracks"]=visual.graph.landmarks.size();
            report["visual_source"]["ranges"]=options.use_ranges?source_ranges:0;
            report["visual_source"]["pixel_rmse_px"]=visual.pixel_rmse;report["visual_source"]["range_rmse_m"]=visual.range_rmse;
            report["visual_source"]["information"]=matrix_node(visual.information);
            report["visual_source"]["gradient"]=vector_node(visual.gradient);
            report["visual_motion_information"]=matrix_node(motion.sqrt_information);
            report["visual_motion_offset"]=vector_node(motion.offset);
            report["missing_scan_pairs"]=missing_scan_pairs;
            report["rank"]=result.rank;report["dimension"]=result.dimension;report["latest_rank"]=result.latest_rank;
            report["source_conflicts"]=result.source_conflicts;report["group_rejections"]=result.group_rejections;
            report["numerical_rank"]=result.numerical_rank;
            report["visual_rank"]=result.visual_rank;report["lidar_rank"]=result.lidar_rank;
            report["visual_min_retention"]=result.visual_min_retention;
            report["removed_landmarks"]=result.removed_landmarks;report["removed_ranges"]=result.removed_ranges;
            report["step_cost_scope"]="local fixed IRLS and directional residual filter; changes between linearizations";
            if(!graph.landmarks.empty())report["pixel_rmse_px"]=result.pixel_rmse;
            else report["pixel_rmse_px"]=YAML::Node();
            if(options.use_ranges&&!graph.landmarks.empty())report["range_rmse_m"]=result.range_rmse;
            else report["range_rmse_m"]=YAML::Node();
            report["eigenvalues"]=vector_node(result.eigenvalues);report["latest_eigenvalues"]=vector_node(result.latest_eigenvalues);
            report["latest_information_scope"]="right increment of latest adjacent relative pose; earlier variable poses eliminated after state transform; fixed window anchor, support-filtered, scaled";
            for(int i=begin;i<stop;++i) {
                report["input_poses"].push_back(pose_node(outer==0?window_input[i]:poses[i]));
                report["joint_input_poses"].push_back(pose_node(poses[i]));
                report["visual_source"]["poses"].push_back(pose_node(visual.graph.poses[i]));
                report["output_poses"].push_back(pose_node(result.graph.poses[i]));
            }
            for(const auto& s:result.steps){YAML::Node n;n["iteration"]=s.iteration;n["cost_before"]=s.cost_before;n["cost_after"]=s.cost_after;
                n["rank"]=s.rank;n["step_norm"]=s.step_norm;n["weak_step_norm"]=s.weak_step_norm;n["accepted"]=s.accepted;
                n["source_conflicts"]=s.source_conflicts;n["group_rejections"]=s.group_rejections;
                n["numerical_rank"]=s.numerical_rank;n["visual_rank"]=s.visual_rank;n["lidar_rank"]=s.lidar_rank;
                n["visual_min_retention"]=s.visual_min_retention;
                n["rejected"]=s.rejected;n["association_rejections"]=s.association_rejections;
                n["damping"]=s.damping;report["steps"].push_back(n);}
            // Consecutive YAML sequence entries remain one readable sequence.
            // Append completed windows instead of reserializing all past frames.
            YAML::Node completed_window(YAML::NodeType::Sequence);completed_window.push_back(report);
            window_log<<completed_window<<'\n';window_log.flush();
            if(!window_log)throw std::runtime_error("cannot append window report");
            const std::string stem="window_"+std::to_string(stop)+"_outer_"+std::to_string(outer);
            matrix_file(out/(stem+"_information.csv"),result.information);
            matrix_file(out/(stem+"_strong_basis.csv"),result.strong_basis);
            graph=result.graph;poses=graph.poses;
            bool valid=result.dimension>0&&(result.converged||result.iterations>0||visual.converged||visual.iterations>0)&&result.latest_rank>0;
            status[stop-1]=valid?(result.converged&&result.latest_rank==6?"supported":"partial"):"unavailable";
            history[stop-1]=history[stop-2]&&status[stop-1]=="supported";
            const bool can_reassociate=result.iterations>0&&
                (result.reason=="cost_stagnation"||result.reason=="iteration_limit");
            // A fixed-association inner solve can stop at one R boundary.
            // Refresh only those observations in the next outer iteration;
            // their visual tracks and optimized points remain available.
            const bool can_refresh=refresh&&result.reason=="no_valid_descent_step";
            if(!result.converged&&!can_reassociate&&!can_refresh)break;
        }
        if(status[stop-1]!="unavailable")++accepted_windows;
        if(status[stop-1]=="supported")++full_windows;
    }
    write_tum(out/"diagnostic_all_states.tum",data,poses);
    if(single_window>=0) {
        std::ifstream all_states(out/"diagnostic_all_states.tum");std::ofstream core(out/"diagnostic_window.tum");std::string row;
        for(std::size_t i=0;i<end&&std::getline(all_states,row);++i)if(i>=static_cast<std::size_t>(single_window))core<<row<<'\n';
    }
    std::ifstream all(out/"diagnostic_all_states.tum");std::ofstream trajectory(out/"trajectory.tum"),states(out/"status.csv");
    states<<"frame,local_status,cumulative_supported,frontend_initialized\n";std::string line;
    for(std::size_t i=0;i<end;++i) {
        if(!std::getline(all,line))throw std::runtime_error("trajectory export truncated");
        if(status[i]!="unavailable")trajectory<<line<<'\n';
        states<<i<<','<<status[i]<<','<<history[i]<<','<<frontend.initialized[i]<<'\n';
    }
    YAML::Node summary;summary["requested_frames"]=end;summary["exported_frames"]=accepted_windows+1;
    summary["processed_windows"]=single_window>=0?1:static_cast<int>(end)-1;
    summary["locally_supported_windows"]=full_windows;summary["partial_windows"]=accepted_windows-full_windows;
    summary["unavailable_windows"]=(single_window>=0?1:static_cast<int>(end)-1)-accepted_windows;
    summary["unclassified_prefix_frames"]=single_window>=0?static_cast<int>(end)-2:0;
    if(rebuild_pnp && single_window<0) summary["initialized_nonanchor_frames"]=std::count(entry_initialized.begin()+1,entry_initialized.end(),true);
    summary["frontend_reason"]=frontend.reason;summary["cumulative_supported"]=static_cast<bool>(history.back());
    summary["elapsed_s"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    summary["accuracy_verified"]=false;summary["note"]="diagnostic_all_states includes initial-dependent/unavailable states; trajectory omits unavailable frames; support is not ground-truth accuracy";
    yaml_file(out/"summary.yaml",summary);std::cout<<summary<<std::endl;
    return history.back()?0:3;
 } catch(const std::exception& e){std::cerr<<"tracking: "<<e.what()<<std::endl;return 2;}
}
