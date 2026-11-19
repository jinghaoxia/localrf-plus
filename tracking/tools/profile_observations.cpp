// Offline observation-profile diagnostic. Never reads ground truth.
// Uses a separately frozen core build so production experiments can proceed.
#include "tracking/core.hpp"
#include <yaml-cpp/yaml.h>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
using namespace tracking;
namespace {
constexpr double pi=3.14159265358979323846;
Pose read_pose(const YAML::Node& n){Eigen::Matrix4d m;for(int k=0;k<16;++k)m(k/4,k%4)=n[k].as<double>();return Pose(m);}
YAML::Node pose_node(const Pose& p){YAML::Node n;for(int i=0;i<4;++i)for(int j=0;j<4;++j)n.push_back(p.matrix()(i,j));return n;}
Eigen::VectorXd scales(int n,const Options& o){Eigen::VectorXd d(n);for(int k=0;k<n;++k)d[k]=k%6<3?o.rotation_scale:o.translation_scale;return d;}
struct Target {TimeSupport a,b;gtsam::Rot3 reference;int axis=0;double angle=0.;};
gtsam::Rot3 target_rotation(const Graph& g,const Target& t){return timed_pose(g.poses,t.a).rotation().between(timed_pose(g.poses,t.b).rotation());}
double coordinate(const Graph& g,const Target& t){return gtsam::Rot3::Logmap(t.reference.between(target_rotation(g,t)))[t.axis];}
Eigen::RowVectorXd constraint_jacobian(const Graph& g,const Target& t,const Eigen::VectorXd& d){
    Eigen::RowVectorXd j(d.size());const double e=1e-5;
    for(int k=0;k<d.size();++k){if(k%6>=3){j[k]=0.;continue;}Graph a=g,b=g;Vec6 dx=Vec6::Zero();dx[k%6]=e*d[k];int f=g.begin+1+k/6;
        a.poses[f]=g.poses[f].compose(Pose::Expmap(dx));b.poses[f]=g.poses[f].compose(Pose::Expmap(-dx));j[k]=(coordinate(a,t)-coordinate(b,t))/(2*e);}
    return j;
}
void impose(Graph& g,const Target& t,const Eigen::VectorXd& d){
    for(int it=0;it<8;++it){const double error=t.angle-coordinate(g,t);if(std::abs(error)<1e-11)return;
        const auto j=constraint_jacobian(g,t,d);if(j.squaredNorm()<1e-16)throw std::runtime_error("profile coordinate has no free derivative");
        const Eigen::VectorXd dx=d.asDiagonal()*j.transpose()*(error/j.squaredNorm());
        for(int f=g.begin+1;f<g.end;++f)g.poses[f]=g.poses[f].compose(Pose::Expmap(dx.segment<6>(6*(f-g.begin-1))));}
    if(std::abs(t.angle-coordinate(g,t))>1e-8)throw std::runtime_error("profile constraint not imposed");
}
Pose relative(const Graph& g,const ScanConstraint& s){return timed_pose(g.poses,s.first_support).compose(g.calibration.body_lidar).between(timed_pose(g.poses,s.second_support).compose(g.calibration.body_lidar));}
// Exact point-to-plane rows before the production direction projection/floor.
std::pair<Eigen::VectorXd,Eigen::MatrixXd> geometric_rows(const ScanConstraint& s,const Pose& p){
    Eigen::VectorXd r(s.correspondences.size());Eigen::MatrixXd j(r.size(),6);const auto R=p.rotation().matrix();const auto inv=p.inverse();
    for(int k=0;k<r.size();++k){const auto& c=s.correspondences[k];const auto v=c.reverse?inv.transformFrom(c.point):p.transformFrom(c.point);
        r[k]=c.sqrt_weight*c.normal.dot(v-c.center);Eigen::Matrix<double,3,6> b;
        if(c.reverse){b.leftCols<3>()=skew(v);b.rightCols<3>()=-Eigen::Matrix3d::Identity();}
        else{b.leftCols<3>()=-R*skew(c.point);b.rightCols<3>()=R;}j.row(k)=c.sqrt_weight*c.normal.transpose()*b;}
    return {r,j};
}
Linearization model(const Graph& g,const Options& o,bool raw,bool derivatives=true){
    auto out=linearize(g,o,true,!raw,derivatives);if(!raw)return out;
    const int n=out.H.rows();
    for(const auto& s:g.scans){const Pose current=relative(g,s);const auto [r,j]=geometric_rows(s,current);out.cost+=.5*r.squaredNorm();out.scan_rows+=r.size();
        if(!derivatives)continue;Eigen::MatrixXd chain=Eigen::MatrixXd::Zero(6,n);std::set<int> keys{s.first_support.a,s.first_support.b,s.second_support.a,s.second_support.b};
        for(int f:keys)if(f>g.begin&&f<g.end)for(int k=0;k<6;++k){Graph a=g,b=g;Vec6 dx=Vec6::Zero();dx[k]=1e-6;
            a.poses[f]=g.poses[f].compose(Pose::Expmap(dx));b.poses[f]=g.poses[f].compose(Pose::Expmap(-dx));
            chain.col(6*(f-g.begin-1)+k)=(Pose::Logmap(current.between(relative(a,s)))-Pose::Logmap(current.between(relative(b,s))))/2e-6;}
        const Eigen::MatrixXd a=j*chain;out.H.noalias()+=a.transpose()*a;out.g.noalias()+=a.transpose()*r;
    }
    return out;
}
struct Fit {Graph graph;double cost=0.,gradient=0.;int accepted=0;std::string reason;};
Fit profile(Graph graph,const Options& o,bool raw,const Target& t,int iterations){
    Fit result;const auto d=scales(6*(graph.end-graph.begin-1),o);impose(graph,t,d);double lambda=1e-3;
    for(int iteration=0;iteration<iterations;++iteration){
        const auto lin=model(graph,o,raw);const auto reduced=schur(lin);const auto c=constraint_jacobian(graph,t,d);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(c,Eigen::ComputeFullV);const Eigen::MatrixXd basis=svd.matrixV().rightCols(d.size()-1);
        const Eigen::MatrixXd h=basis.transpose()*d.asDiagonal()*reduced.H*d.asDiagonal()*basis;
        const Eigen::VectorXd gradient=basis.transpose()*d.asDiagonal()*reduced.g;
        result.gradient=gradient.lpNorm<Eigen::Infinity>();double point_gradient=0.;for(const auto& p:lin.points)point_gradient=std::max(point_gradient,p.g.norm());
        if(result.gradient<1e-6&&point_gradient<1e-6){result.reason="projected_gradient";break;}
        bool accepted=false;
        for(int trial=0;trial<8&&!accepted;++trial){Eigen::MatrixXd damped=h;damped.diagonal().array()+=lambda;
            Eigen::VectorXd q=-basis*damped.ldlt().solve(gradient);if(q.norm()>5.)q*=5./q.norm();const Eigen::VectorXd dx=d.asDiagonal()*q;
            std::vector<Eigen::Vector3d> dp;for(std::size_t k=0;k<lin.points.size();++k)dp.push_back(reduced.point_step_constant[k]+reduced.point_step_pose[k]*dx);
            for(int b=0;b<10&&!accepted;++b){const double alpha=std::ldexp(1.,-b);Graph candidate=graph;
                for(int f=graph.begin+1;f<graph.end;++f)candidate.poses[f]=graph.poses[f].compose(Pose::Expmap(alpha*dx.segment<6>(6*(f-graph.begin-1))));
                for(std::size_t k=0;k<dp.size();++k)candidate.landmarks[k].point+=alpha*dp[k];
                try{impose(candidate,t,d);const double cost=model(candidate,o,raw,false).cost;
                    if(cost<lin.cost-1e-12){graph=std::move(candidate);accepted=true;++result.accepted;lambda=std::max(1e-9,lambda*.3);
                        if(lin.cost-cost<1e-9){result.reason="cost_stagnation";} }
                }catch(const std::exception&){}
            }
            if(!accepted)lambda*=10.;
        }
        if(!accepted){result.reason="no_descent";break;}
        if(!result.reason.empty())break;
    }
    if(result.reason.empty())result.reason="iteration_limit";result.cost=model(graph,o,raw,false).cost;result.graph=std::move(graph);return result;
}
std::vector<ScanConstraint> scans(const Dataset& data,const Frontend& front,const Graph& g,const Options& o){
    std::vector<ScanConstraint> result;for(int j=g.begin;j+1<g.end;++j){
        auto a=time_support(data.pairs,data.pairs[j].lidar_us,g.begin,g.end,o),b=time_support(data.pairs,data.pairs[j+1].lidar_us,g.begin,g.end,o);if(!a||!b)continue;
        const auto T=timed_pose(g.poses,*a).compose(g.calibration.body_lidar).between(timed_pose(g.poses,*b).compose(g.calibration.body_lidar));
        auto s=associate_scan(front.packets[j].points,front.packets[j+1].points,T,o);s.first=j;s.second=j+1;s.first_support=*a;s.second_support=*b;
        if(s.correspondences.size()>=40)result.push_back(std::move(s));}
    return result;
}
struct Domain {int ranges=0,invalid=0;double maximum=0.;};
Domain domain(const Graph& g,const Options& o,const std::vector<Landmark>& source){Domain out;
    for(const auto& l:source)if(l.range){++out.ranges;const auto& r=*l.range;
        try{const auto pc=g.poses[r.frame].compose(g.calibration.body_camera).transformTo(timed_pose(g.poses,r.support).compose(g.calibration.body_lidar).transformFrom(r.raw_point));
            const double distance=(project(pc,g.calibration.K)-r.pixel).norm();out.maximum=std::max(out.maximum,distance);if(pc.z()<=.1||distance>o.association_radius_px+1e-6)++out.invalid;
        }catch(const std::exception&){++out.invalid;}}
    return out;
}
void refresh_range_measurements(Graph& g,const Dataset& data,const Frontend& front,const Options& o){
    for(auto& l:g.landmarks)l.range.reset();
    for(int frame=g.begin;frame<g.end;++frame){std::vector<Eigen::Vector2d> pixels;std::vector<int> indices;
        for(int k=0;k<static_cast<int>(g.landmarks.size());++k)for(const auto& p:g.landmarks[k].pixels)if(p.frame==frame){pixels.push_back(p.uv);indices.push_back(k);}
        const auto obs=associate_ranges(data,front.packets,g.poses,frame,pixels,g.begin,g.end,o);
        for(int k=0;k<static_cast<int>(obs.size());++k)if(obs[k]){auto& old=g.landmarks[indices[k]].range;if(!old||obs[k]->sigma<old->sigma)old=obs[k];}
    }
}
YAML::Node support_node(const TimeSupport& t){YAML::Node n;n["a"]=t.a;n["b"]=t.b;n["alpha"]=t.alpha;return n;}
void self_test(){
    Options o;o.huber=1e9;Graph g;g.begin=0;g.end=2;g.poses={Pose(),Pose(gtsam::Rot3::RzRyRx(.03,-.02,.01),{.1,-.1,.05})};
    MotionConstraint m;m.begin=0;m.end=2;m.reference={Pose(),Pose()};m.rotation_scale=o.rotation_scale;m.translation_scale=o.translation_scale;m.sqrt_information=100.*Mat6::Identity();m.offset=Vec6::Zero();g.motion=m;
    for(bool asynchronous:{false,true}){Target t;t.a=asynchronous?TimeSupport{0,1,.1,false}:TimeSupport{0,0,0.,false};t.b=asynchronous?TimeSupport{0,1,.7,false}:TimeSupport{1,1,0.,false};t.axis=0;t.angle=.3*pi/180.;
        const auto result=profile(g,o,false,t,40);const double expected=.5*std::pow(100.*.3/(asynchronous?.6:1.),2);
        if(std::abs(result.cost-expected)>1e-5||std::abs(coordinate(result.graph,t)-t.angle)>1e-10||result.graph.poses[1].translation().norm()>1e-7)throw std::runtime_error("synthetic constrained nuisance profile failed");}
    ScanConstraint s;Pose p(gtsam::Rot3::RzRyRx(.03,.02,-.01),{.2,-.1,.05});
    s.correspondences.push_back({{1.,2.,3.},{1.,2.,3.},{.2,.3,.4},2.,false,0});s.correspondences.push_back({{2.,1.,3.},{1.,1.,3.},{.3,.2,.4},3.,true,0});
    const auto result=geometric_rows(s,p);for(int k=0;k<6;++k){Vec6 d=Vec6::Zero();d[k]=1e-6;const Eigen::VectorXd numeric=(geometric_rows(s,p.compose(Pose::Expmap(d))).first-geometric_rows(s,p.compose(Pose::Expmap(-d))).first)/(2e-6);
        if((numeric-result.second.col(k)).norm()>1e-7)throw std::runtime_error("raw geometric Jacobian failed");}
    std::cout<<"profile synthetic constraint, nuisance minimization, asynchronous target and raw ICP Jacobian passed\n";
}
}
int main(int argc,char** argv){try{
    if(argc==2&&std::string(argv[1])=="--self-test"){self_test();return 0;}
    std::filesystem::path dataset,run,out;std::string target_kind="scan";int steps=5,iterations=20;double span=1.;
    for(int i=1;i+1<argc;i+=2){const std::string key=argv[i],value=argv[i+1];if(key=="--dataset")dataset=value;else if(key=="--run")run=value;else if(key=="--out")out=value;else if(key=="--target")target_kind=value;else if(key=="--steps")steps=std::stoi(value);else if(key=="--iterations")iterations=std::stoi(value);else if(key=="--span-deg")span=std::stod(value);else throw std::runtime_error("unknown argument");}
    if(dataset.empty()||run.empty()||out.empty()||steps<1||iterations<1||std::filesystem::exists(out))throw std::runtime_error("invalid arguments or existing output");
    std::filesystem::create_directories(out);const auto windows=YAML::LoadFile((run/"windows.yaml").string());const auto w=windows[0];const int begin=w["begin"].as<int>(),end=w["end"].as<int>();
    Options o;cv::setNumThreads(1);cv::setRNGSeed(o.seed);auto data=load_dataset(dataset,end);auto front=build_frontend(data,o);
    Graph input;input.begin=begin;input.end=end;input.calibration=data.calibration;input.poses=front.initial;
    for(int j=begin;j<end;++j)input.poses[j]=read_pose(w["input_poses"][j-begin]);input.landmarks=make_landmarks(data,front,input.poses,begin,end,o);
    Options source_options=o;source_options.use_scans=false;const auto source=solve(input,source_options);Graph base=source.graph;base.scans=scans(data,front,base,o);
    if(base.scans.empty())throw std::runtime_error("no valid scan correspondence set");
    Target target;if(target_kind=="image"){target.a={end-2,end-2,0.,false};target.b={end-1,end-1,0.,false};}
    else if(target_kind=="scan"){const ScanConstraint* selected=&base.scans.front();for(const auto& s:base.scans)if(s.first==begin+1)selected=&s;target.a=selected->first_support;target.b=selected->second_support;}
    else throw std::runtime_error("target must be image or scan");target.reference=target_rotation(base,target);
    auto compressed=condense_visual_motion(source,o,"full");YAML::Node report;report["schema"]=1;report["begin"]=begin;report["end"]=end;report["dataset"]=std::filesystem::absolute(dataset).string();report["source_run"]=std::filesystem::absolute(run).string();report["target"]=target_kind;
    report["coordinate"]="Log(R_reference_body_relative^-1 R_body_relative) x/y, radians internally; not global Euler angles";report["target_first_support"]=support_node(target.a);report["target_second_support"]=support_node(target.b);
    report["reference_relative_rotation"]=pose_node(Pose(target.reference,Eigen::Vector3d::Zero()));report["iterations"]=iterations;report["span_degrees"]=span;report["grid_steps_each_side"]=steps;
    report["gt_read"]=false;report["source_reason"]=source.reason;report["association_policy"]="Fixed associations during nuisance minimization. Refreshed values are evaluation-only overlays with separate counts; not comparable minimized objectives. Original R domain is diagnosed but not enforced.";
    report["raw_lidar_definition"]="Same correspondence weights (association-time Huber, spatial budget, sigma), before spectral projection, variance floor and per-mode Huber; quadratic geometric rows.";
    double source_difference=0.;for(int j=begin;j<end;++j){report["source_poses"].push_back(pose_node(base.poses[j]));source_difference=std::max(source_difference,Pose::Logmap(read_pose(w["visual_source"]["poses"][j-begin]).between(base.poses[j])).norm());}
    report["source_reproduction_max_pose_log_norm"]=source_difference;
    std::ofstream csv(out/"profile.csv");csv<<"axis,angle_deg,method,iterations,cost,gradient,reason,range_count,range_domain_invalid,max_range_pixel_distance,icp_points,icp_modes,refresh_cost,refresh_ranges,refresh_icp_points,profile_error_rad\n"<<std::setprecision(17);
    for(int axis=0;axis<2;++axis)for(const std::string method:{"VR_raw","VR_model","L_geometry","L_model","joint_geometry","joint_model"})for(int step=-steps;step<=steps;++step){
        target.axis=axis;target.angle=span*step/steps*pi/180.;Graph graph=base;
        const bool raw=method=="L_geometry"||method=="joint_geometry";
        if(method=="VR_raw"||method=="VR_model")graph.scans.clear();
        if(method=="L_geometry"||method=="L_model")graph.landmarks.clear();
        if(method=="VR_model"||method=="joint_model"){graph.landmarks.clear();graph.motion=compressed;}
        const auto result=profile(graph,o,raw,target,iterations);const auto check=domain(result.graph,o,base.landmarks);
        int points=0,modes=0;for(const auto& s:result.graph.scans){points+=s.correspondences.size();modes+=s.projection.rows();}
        Graph updated=result.graph;if(!updated.scans.empty())updated.scans=scans(data,front,updated,o);if(!updated.landmarks.empty())refresh_range_measurements(updated,data,front,o);
        double refreshed=model(updated,o,raw,false).cost;int fresh_points=0,fresh_ranges=0;for(const auto& s:updated.scans)fresh_points+=s.correspondences.size();for(const auto& l:updated.landmarks)fresh_ranges+=l.range.has_value();
        const double error=coordinate(result.graph,target)-target.angle;
        csv<<axis<<','<<span*step/steps<<','<<method<<','<<result.accepted<<','<<result.cost<<','<<result.gradient<<','<<result.reason<<','<<check.ranges<<','<<check.invalid<<','<<check.maximum<<','<<points<<','<<modes<<','<<refreshed<<','<<fresh_ranges<<','<<fresh_points<<','<<error<<'\n';csv.flush();
        YAML::Node row;row["axis"]=axis;row["angle_deg"]=span*step/steps;row["method"]=method;row["cost"]=result.cost;row["gradient"]=result.gradient;row["reason"]=result.reason;row["range_domain_invalid"]=check.invalid;
        for(int f=begin;f<end;++f)row["poses"].push_back(pose_node(result.graph.poses[f]));report["profiles"].push_back(row);
        std::cout<<axis<<' '<<method<<' '<<span*step/steps<<" cost="<<result.cost<<" domain="<<check.invalid<<" gradient="<<result.gradient<<'\n'<<std::flush;
    }
    std::ofstream yaml(out/"profile.yaml");yaml<<report<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}
