#include "tracking/core.hpp"
#include <yaml-cpp/yaml.h>
#include <Eigen/Eigenvalues>
#include <chrono>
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
void matrix_file(const std::filesystem::path& path,const Eigen::MatrixXd& matrix) {
    std::ofstream out(path);out<<std::setprecision(17);
    for(int r=0;r<matrix.rows();++r){for(int c=0;c<matrix.cols();++c){if(c)out<<',';out<<matrix(r,c);}out<<'\n';}
}
void yaml_file(const std::filesystem::path& path,const YAML::Node& node) {
    std::ofstream out(path);if(!out)throw std::runtime_error("cannot write output");out<<node<<'\n';
}
void help() {
    std::cout<<"No-plane visual-LiDAR directional factor-graph tracking (algorithm validation)\n"
      "tracking_cli --dataset-dir DIR --end N --out NEW_DIR [--mode directional|plain]\n"
      "  [--scans 0|1] [--ranges 0|1] [--window 5] [--iterations 30] [--outer-iterations 2]\n"
      "  [--max-features 600] [--max-tracks 400] [--start-extrapolation 0|1]\n"
      "  [--step-scale 1] [--step-reference previous/windows.yaml] [--seed 71]\n"
      "  [--single-window-start B]  Diagnose only [B,end), with common frontend initialization.\n"
      "Input scans must be upstream-deskewed to lidar_utc_us. No GT is read.\n";
}
}
int main(int argc,char** argv) {
 try {
    std::filesystem::path directory,out,step_reference;std::size_t end=0;int single_window=-1;Options options;
    for(int i=1;i<argc;++i) {
        std::string a=argv[i];if(a=="--help"){help();return 0;}
        if(i+1>=argc)throw std::invalid_argument("missing value for "+a);
        std::string v=argv[++i];
        if(a=="--dataset-dir")directory=v;else if(a=="--out")out=v;
        else if(a=="--end")end=std::stoul(v);
        else if(a=="--window")options.window=std::stoi(v);
        else if(a=="--iterations")options.iterations=std::stoi(v);
        else if(a=="--outer-iterations")options.outer_iterations=std::stoi(v);
        else if(a=="--max-features")options.max_features=std::stoi(v);
        else if(a=="--max-tracks")options.max_tracks=std::stoi(v);
        else if(a=="--seed")options.seed=std::stoul(v);
        else if(a=="--mode") {if(v!="directional"&&v!="plain")throw std::invalid_argument("unknown mode");options.directional=v=="directional";}
        else if(a=="--scans"||a=="--ranges"||a=="--start-extrapolation") {
            if(v!="0"&&v!="1")throw std::invalid_argument("boolean must be 0 or 1");
            if(a=="--scans")options.use_scans=v=="1";else if(a=="--ranges")options.use_ranges=v=="1";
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
    if(std::filesystem::exists(out))throw std::invalid_argument("output must be a new directory");
    auto data=load_dataset(directory,end);cv::setNumThreads(1);cv::setRNGSeed(options.seed);
    YAML::Node reference;if(!step_reference.empty())reference=YAML::LoadFile(step_reference.string());
    std::filesystem::create_directories(out);
    const auto start=std::chrono::steady_clock::now();
    YAML::Node manifest;manifest["schema"]=1;manifest["dataset"]=std::filesystem::absolute(directory).string();
    manifest["end"]=end;manifest["window"]=options.window;manifest["seed"]=options.seed;
    manifest["single_window_start"]=single_window;
    manifest["scans"]=options.use_scans;manifest["ranges"]=options.use_ranges;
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
    manifest["information"]="conditional observation information, no LM damping/prior; not calibrated global covariance";
    manifest["initial_trajectory"]="includes numerical predictions for failed PnP; see frontend.csv; failed initialization is never exported as supported";
    yaml_file(out/"manifest.yaml",manifest);
    auto frontend=build_frontend(data,options);write_tum(out/"initial.tum",data,frontend.initial);
    std::ofstream pixels(out/"pixels.csv"),front(out/"frontend.csv"),ranges(out/"ranges.csv");
    pixels<<"track,frame,u,v\n"<<std::setprecision(17);
    for(const auto& t:frontend.tracks)for(const auto& p:t.pixels)pixels<<t.id<<','<<p.frame<<','<<p.uv.x()<<','<<p.uv.y()<<'\n';
    front<<"frame,initialized,pnp_inliers\n";
    for(std::size_t i=0;i<frontend.initial.size();++i)front<<i<<','<<frontend.initialized[i]<<','<<frontend.pnp_inliers[i]<<'\n';
    ranges<<"window_end,outer,track,frame,scan,raw_id,x,y,z,range,sigma,pixel_distance,spread,neighbors,a,b,alpha\n"<<std::setprecision(17);
    auto poses=frontend.initial;std::vector<std::string> status(end,"unavailable");status[0]="anchor";
    std::vector<bool> history(end,false);history[0]=true;
    YAML::Node windows(YAML::NodeType::Sequence);int accepted_windows=0,full_windows=0;
    for(int stop=single_window>=0?static_cast<int>(end):2;stop<=static_cast<int>(end);++stop) {
        const int begin=single_window>=0?single_window:std::max(0,stop-options.window);
        poses[stop-1]=poses[stop-2].compose(frontend.initial[stop-2].between(frontend.initial[stop-1]));
        for(int outer=0;outer<options.outer_iterations;++outer) {
            Graph graph;graph.begin=begin;graph.end=stop;graph.calibration=data.calibration;graph.poses=poses;
            graph.landmarks=make_landmarks(data,frontend,poses,begin,stop,options);
            YAML::Node scan_reports(YAML::NodeType::Sequence);
            if(options.use_scans)for(int j=begin;j+1<stop;++j) {
                auto a=time_support(data.pairs,data.pairs[j].lidar_us,begin,stop,options);
                auto b=time_support(data.pairs,data.pairs[j+1].lidar_us,begin,stop,options);
                if(!a||!b)continue;
                Pose ya=timed_pose(poses,*a).compose(data.calibration.body_lidar);
                Pose yb=timed_pose(poses,*b).compose(data.calibration.body_lidar);
                auto factor=scan_constraint(frontend.packets[j].points,frontend.packets[j+1].points,ya.between(yb),options);
                factor.first=j;factor.second=j+1;factor.first_support=*a;factor.second_support=*b;
                YAML::Node sr;sr["first"]=j;sr["second"]=j+1;sr["rank"]=factor.sqrt_information.rows();
                sr["reason"]=factor.reason;sr["pairs"]=factor.pairs;sr["profile_consistency"]=factor.profile_consistency;
                sr["block_consistency"]=factor.block_consistency;sr["eigenvalues"]=vector_node(factor.eigenvalues);
                scan_reports.push_back(sr);if(factor.sqrt_information.rows())graph.scans.push_back(std::move(factor));
            }
            std::set<std::pair<int,std::size_t>> rawids;
            for(const auto& p:graph.landmarks)if(p.range) {
                const auto& r=*p.range;
                if(!rawids.emplace(r.scan,r.raw_id).second)throw std::logic_error("duplicate range raw ID");
                ranges<<stop<<','<<outer<<','<<p.id<<','<<r.frame<<','<<r.scan<<','<<r.raw_id<<','
                  <<r.raw_point.x()<<','<<r.raw_point.y()<<','<<r.raw_point.z()<<','<<r.range<<','<<r.sigma<<','
                  <<r.pixel_distance<<','<<r.spread<<','<<r.neighbors<<','<<r.support.a<<','<<r.support.b<<','<<r.support.alpha<<'\n';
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
                     <<" tracks, "<<rawids.size()<<" ranges, "<<graph.scans.size()<<" scan constraints"<<std::endl;
            auto result=solve(graph,run_options,[&](const Graph& candidate){
                for(const auto& s:candidate.scans)if(!scan_domain_valid(s,candidate.poses,data.calibration,frontend.packets,options))return false;
                return true;
            },[&](const StepRecord& s){std::cout<<"  iter "<<s.iteration<<" cost "<<s.cost_after<<" rank "<<s.rank
                         <<" accepted "<<s.accepted<<" rejected "<<s.rejected<<std::endl;});
            YAML::Node report;report["begin"]=begin;report["end"]=stop;report["outer"]=outer;
            report["converged"]=result.converged;report["reason"]=result.reason;
            report["frontend_initialized"]=static_cast<bool>(frontend.initialized[stop-1]);
            report["iterations"]=result.iterations;report["rejected"]=result.rejected;
            report["initial_cost"]=result.initial_cost;report["final_cost"]=result.final_cost;
            report["tracks"]=graph.landmarks.size();report["ranges"]=rawids.size();report["scan_reports"]=scan_reports;
            report["rank"]=result.rank;report["dimension"]=result.dimension;report["latest_rank"]=result.latest_rank;
            report["pixel_rmse_px"]=result.pixel_rmse;report["range_rmse_m"]=result.range_rmse;
            report["eigenvalues"]=vector_node(result.eigenvalues);report["latest_eigenvalues"]=vector_node(result.latest_eigenvalues);
            report["latest_information_scope"]="right increment of latest adjacent relative pose; earlier variable poses eliminated after state transform; fixed window anchor, support-filtered, scaled";
            for(int i=begin;i<stop;++i){report["input_poses"].push_back(pose_node(poses[i]));report["output_poses"].push_back(pose_node(result.graph.poses[i]));}
            for(const auto& s:result.steps){YAML::Node n;n["iteration"]=s.iteration;n["cost_before"]=s.cost_before;n["cost_after"]=s.cost_after;
                n["rank"]=s.rank;n["step_norm"]=s.step_norm;n["weak_step_norm"]=s.weak_step_norm;n["accepted"]=s.accepted;
                n["rejected"]=s.rejected;n["damping"]=s.damping;report["steps"].push_back(n);}
            windows.push_back(report);
            const std::string stem="window_"+std::to_string(stop)+"_outer_"+std::to_string(outer);
            matrix_file(out/(stem+"_information.csv"),result.information);
            matrix_file(out/(stem+"_strong_basis.csv"),result.strong_basis);
            poses=result.graph.poses;
            bool valid=frontend.initialized[stop-1]&&result.dimension>0&&(result.converged||result.iterations>0)&&result.latest_rank>0;
            status[stop-1]=valid?(result.converged&&result.latest_rank==6?"supported":"partial"):"unavailable";
            history[stop-1]=history[stop-2]&&status[stop-1]=="supported";
            if(!result.converged)break;
        }
        if(status[stop-1]!="unavailable")++accepted_windows;
        if(status[stop-1]=="supported")++full_windows;
        yaml_file(out/"windows.yaml",windows);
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
    summary["frontend_reason"]=frontend.reason;summary["cumulative_supported"]=static_cast<bool>(history.back());
    summary["elapsed_s"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    summary["accuracy_verified"]=false;summary["note"]="diagnostic_all_states includes initial-dependent/unavailable states; trajectory omits unavailable frames; support is not ground-truth accuracy";
    yaml_file(out/"summary.yaml",summary);std::cout<<summary<<std::endl;
    return history.back()?0:3;
 } catch(const std::exception& e){std::cerr<<"tracking: "<<e.what()<<std::endl;return 2;}
}
