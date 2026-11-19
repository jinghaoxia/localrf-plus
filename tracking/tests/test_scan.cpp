#include "tracking/core.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>

using namespace tracking;
namespace {
using Cloud=std::vector<RawPoint>;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
Vec6 scales(const Options& o){Vec6 d;d.head<3>().setConstant(o.rotation_scale);d.tail<3>().setConstant(o.translation_scale);return d;}
Cloud numbered(const std::vector<Eigen::Vector3d>& p,int residue,const Pose& t=Pose()) {
    Cloud out;for(std::size_t k=0;k<p.size();++k)out.push_back({4*k+residue,t.transformFrom(p[k])});return out;
}
std::vector<Eigen::Vector3d> corner() {
    std::vector<Eigen::Vector3d> out;
    for(int i=-15;i<=15;++i)for(int j=-15;j<=15;++j) {
        out.emplace_back(.16*i,.16*j,4.);out.emplace_back(.16*i,3.,4.+.16*j);out.emplace_back(-3.,.16*i,4.+.16*j);
    }
    return out;
}
void report(const char* title,const ScanConstraint& s){std::cout<<title<<": "<<s.reason<<", rank="<<s.sqrt_information.rows()<<", geometry="<<s.geometric_rank<<", pairs="<<s.pairs<<'\n';}
void metric_motion_and_isolated_pools() {
    Options o;Vec6 x;x<<.012,-.018,.007,.14,-.08,.04;const Pose truth=Pose::Expmap(x);
    auto a=numbered(corner(),3),b=numbered(corner(),1,truth.inverse());
    Vec6 e;e<<.12,-.1,.08,.2,-.2,.15;const Pose initial=truth.compose(Pose::Expmap(scales(o).cwiseProduct(e)));
    const auto fit=associate_scan(a,b,initial,o);report("three surfaces",fit);
    check(fit.reference_pose.equals(initial,1e-12),"association must not run an independent pose fit");
    Graph graph;graph.begin=0;graph.end=2;graph.poses={Pose(),initial};
    auto factor=fit;factor.first_support={0,0,0.,false};factor.second_support={1,1,0.,false};graph.scans.push_back(factor);
    const auto result=solve(graph,o);
    check(fit.sqrt_information.rows()==6,"independent 3D surfaces must retain all six directions");
    check(Pose::Logmap(truth.between(result.graph.poses[1])).norm()<1e-3,"metric ICP must recover known motion");
    const Eigen::MatrixXd h=fit.sqrt_information*scales(o).asDiagonal();
    check((h.transpose()*h).topRightCorner<3,3>().norm()>.01,"rotation/translation coupling must survive");
    for(int k=0;k<100;++k){a.push_back({std::size_t(4*k),{1.,0.,2.}});b.push_back({std::size_t(4*k+2),{20.,4.,3.}});}
    const auto clean=associate_scan(a,b,initial,o);
    check(clean.reference_pose.equals(fit.reference_pose,1e-12)&&clean.sqrt_information.isApprox(fit.sqrt_information,1e-12),"range pool must never leak into ICP");
    check(fit.first_points>2000&&fit.second_points>2000,"reference density must not be truncated to a small budget");
}
void tilted_resampled_plane() {
    Options o;const auto R=gtsam::Rot3::RzRyRx(.38,-.27,.49).matrix();std::vector<Eigen::Vector3d> a,b;
    for(int i=-15;i<=15;++i)for(int j=-15;j<=15;++j) {
        a.push_back(R*Eigen::Vector3d(.16*i,.16*j,3.));b.push_back(R*Eigen::Vector3d(.16*i+.061,.16*j-.043,3.));
    }
    Vec6 error=Vec6::Zero();error.head<3>()=.01*R.col(0);error.tail<3>()=.03*R.col(2);
    const auto fit=associate_scan(numbered(a,3),numbered(b,1),Pose::Expmap(error),o);report("tilted resampled plane",fit);
    check(fit.sqrt_information.rows()==3,"one plane should retain two tilts and normal distance");
    const Eigen::MatrixXd h=fit.sqrt_information*scales(o).asDiagonal();
    for(int k=0;k<2;++k){Vec6 v=Vec6::Zero();v.tail<3>()=R.col(k);check((h*v).norm()<.05,"resampling must not create tangent translation information");}
    Vec6 yaw=Vec6::Zero();yaw.head<3>()=R.col(2);
    check((h*yaw).norm()<.05,"rotation about plane normal is unobserved");
    Graph graph;graph.begin=0;graph.end=2;graph.poses={Pose(),Pose::Expmap(error)};
    auto factor=fit;factor.first_support={0,0,0.,false};factor.second_support={1,1,0.,false};graph.scans.push_back(factor);
    const auto result=solve(graph,o);
    check((fit.sqrt_information*Pose::Logmap(result.graph.poses[1])).norm()<.01,"supported direct ICP must correct tilt and height");
}
void stripes_and_invalid_normals() {
    Options o;std::vector<Eigen::Vector3d> a,b;
    for(int row=-2;row<=2;++row)for(int i=-35;i<=35;++i){a.emplace_back(.13*i,1.3*row,4.);b.emplace_back(.13*i+.049,1.3*row+.25,4.);}
    const auto fit=associate_scan(numbered(a,3),numbered(b,1),Pose(),o);report("scan stripe resampling",fit);
    const Eigen::MatrixXd h=fit.sqrt_information*scales(o).asDiagonal();
    check(h.col(3).squaredNorm()<.01&&h.col(4).squaredNorm()<.01&&h.col(2).squaredNorm()<.01,"sampling stripes must not act as physical tangent features");
    a.clear();b.clear();for(int i=-100;i<=100;++i){a.emplace_back(.05*i,0.,4.);b.emplace_back(.05*i,0.,4.);}
    const auto line=associate_scan(numbered(a,3),numbered(b,1),Pose(),o);
    check(line.sqrt_information.rows()==0,"a line cannot supply a unique tangent normal");
}
void no_geometry_and_options() {
    Options o;check(o.use_scans&&o.use_ranges,"default visual source must have metric ranges");
    check(associate_scan({}, {},Pose(),o).sqrt_information.rows()==0,"empty ICP must be local absence of information");
    o.rotation_scale=0.;bool rejected=false;try{associate_scan({}, {},Pose(),o);}catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"invalid scales must fail");
}
void uncertainty_and_foreground_controls() {
    Options bounded;bounded.scan_variance_floor=.04;Options empirical=bounded;empirical.scan_variance_floor=0.;
    const auto a=numbered(corner(),3),b=numbered(corner(),1);
    const auto limited=associate_scan(a,b,Pose(),bounded),open=associate_scan(a,b,Pose(),empirical);
    const Eigen::MatrixXd ja=limited.sqrt_information*scales(bounded).asDiagonal();
    const Eigen::MatrixXd jb=open.sqrt_information*scales(empirical).asDiagonal();
    Eigen::SelfAdjointEigenSolver<Mat6> ea(ja.transpose()*ja),ed(jb.transpose()*jb-ja.transpose()*ja);
    check(ea.eigenvalues().maxCoeff()<=25.+1e-8,"explicit variance floor must cap model information");
    check(ed.eigenvalues().minCoeff()>-1e-7&&ed.eigenvalues().maxCoeff()>25.,"zero floor must preserve measured curvature rather than silently retain the ceiling");
    Options filtered=bounded;filtered.scan_front_filter=true;
    // An extrinsic translation moves this body-frame foreground out of the box;
    // filtering in raw lidar coordinates would still remove the same points.
    std::vector<Eigen::Vector3d> front;for(int i=0;i<10;++i)front.emplace_back(3.+.2*i,0.,1.);
    const auto raw_a=numbered(front,3),raw_b=numbered(front,1);
    check(associate_scan(raw_a,raw_b,Pose(),filtered).first_points==0,"body foreground box did not remove the declared candidates");
    check(associate_scan(raw_a,raw_b,Pose(),filtered,Pose(gtsam::Rot3(),{0.,4.,0.})).first_points==10,
          "foreground filtering must use full body-lidar calibration");
}
void contiguous_region_groups_and_bias() {
    Options spatial;spatial.scan_spatial_groups=true;
    std::vector<Eigen::Vector3d> reference,biased;
    for(int sx:{-1,1})for(int sy:{-1,1})for(const auto& p:corner()) {
        const Eigen::Vector3d shifted=p+Eigen::Vector3d(4.5*sx,4.5*sy,0.);
        reference.push_back(shifted);
        biased.push_back(shifted+Eigen::Vector3d(0.,0.,sx>0&&sy>0?.18:0.));
    }
    const auto a=numbered(reference,3),clean_b=numbered(reference,1),biased_b=numbered(biased,1);
    const auto clean=associate_scan(a,clean_b,Pose(),spatial);
    const auto local_bias=associate_scan(a,biased_b,Pose(),spatial);
    Options hashed=spatial;hashed.scan_spatial_groups=false;
    const auto mixed_bias=associate_scan(a,biased_b,Pose(),hashed);
    report("contiguous unbiased geometry",clean);report("contiguous regional bias",local_bias);
    std::cout<<"regional disagreement: clean="<<clean.block_consistency<<", contiguous="<<local_bias.block_consistency
             <<", hash="<<mixed_bias.block_consistency<<"; group ranks="<<local_bias.group_ranks.transpose()<<'\n';
    check(clean.sqrt_information.rows()>=3,"unbiased distributed geometry must retain supported motion with contiguous groups");
    check((clean.group_weights.array()>0.).all()&&(clean.group_ranks.array()>=3).all(),
          "contiguous region diagnostics must expose populated geometric supports");
    check(local_bias.block_consistency>clean.block_consistency+.02,
          "contiguous regional bias must affect the leave-region-out proposal");
    // Report the hashed comparison without promising that every regional error
    // is separable or that contiguous groups always retain more/better modes.

    const Pose extrinsic(gtsam::Rot3::RzRyRx(.03,-.02,.7),{2.,-3.,.4});
    const Pose initial(gtsam::Rot3::RzRyRx(.002,-.003,.001),{.01,-.02,.005});
    const auto transformed=associate_scan(a,clean_b,initial,spatial,extrinsic);
    std::array<std::vector<double>,2> values;
    for(const auto& row:transformed.correspondences) {
        const auto body=extrinsic.transformFrom(row.reverse?row.point:initial.transformFrom(row.point));
        values[0].push_back(body.x());values[1].push_back(body.y());
    }
    Eigen::Vector2d split;
    for(int axis=0;axis<2;++axis) {
        auto& v=values[axis];std::sort(v.begin(),v.end());const auto middle=v.size()/2;
        split[axis]=v.size()%2?v[middle]:.5*(v[middle-1]+v[middle]);
    }
    Eigen::Vector4d weights=Eigen::Vector4d::Zero();
    for(const auto& row:transformed.correspondences) {
        const auto body=extrinsic.transformFrom(row.reverse?row.point:initial.transformFrom(row.point));
        const unsigned expected=(body.x()>=split.x()?1u:0u)+(body.y()>=split.y()?2u:0u);
        check(row.group==expected,"both ICP directions must use initial first-body XY and its median split");
        weights[row.group]+=row.sqrt_weight*row.sqrt_weight;
    }
    check(weights.isApprox(transformed.group_weights,1e-12),"reported group weights must include actual residual weights and spatial budget");
}
void common_bias_is_not_identifiable_from_regions() {
    Options o;o.scan_spatial_groups=true;std::vector<Eigen::Vector3d> plane;
    for(int i=-20;i<=20;++i)for(int j=-20;j<=20;++j)plane.emplace_back(.16*i,.16*j,4.);
    Vec6 bias=Vec6::Zero();bias[0]=.012;bias[1]=-.008;bias[5]=.03;
    const Pose apparent=Pose::Expmap(bias);
    // This coherent sensor-frame distortion is observationally identical to a
    // real rigid relative motion. Region consistency cannot decide which it is.
    const auto fit=associate_scan(numbered(plane,3),numbered(plane,1,apparent.inverse()),apparent,o);
    report("all-region coherent apparent motion",fit);
    check(fit.sqrt_information.rows()==3,"a coherent planar observation must retain its three supported modes");
    check(icp_residual(fit,apparent).first.norm()<1e-6&&icp_residual(fit,Pose()).first.norm()>.1,
          "a common pose bias can fit every region while disagreeing with externally assumed zero motion");
}
}
int main(){try{no_geometry_and_options();metric_motion_and_isolated_pools();tilted_resampled_plane();stripes_and_invalid_normals();uncertainty_and_foreground_controls();contiguous_region_groups_and_bias();common_bias_is_not_identifiable_from_regions();return 0;}
catch(const std::exception& e){std::cerr<<"ICP test: "<<e.what()<<'\n';return 1;}}
