#include "fixtures.hpp"
#include <Eigen/Eigenvalues>
#include <iostream>
#include <stdexcept>
using namespace tracking;
namespace {
void check(bool b,const char* message){if(!b)throw std::runtime_error(message);}
Result source() {
    Result r;r.graph.begin=1;r.graph.end=4;r.graph.poses={Pose(),Pose(gtsam::Rot3::RzRyRx(.2,-.1,.3),{2.,-1.,.5}),
        Pose(gtsam::Rot3::RzRyRx(.21,-.08,.35),{2.2,-.95,.53}),Pose(gtsam::Rot3::RzRyRx(.22,-.07,.38),{2.4,-.9,.55})};
    Eigen::MatrixXd a=Eigen::MatrixXd::Identity(12,12)*100.;
    for(int i=0;i<11;++i){a(i,i+1)=25.;a(i+1,i)=8.;}
    r.information=a.transpose()*a;r.gradient=Eigen::VectorXd::LinSpaced(12,-.1,.2);return r;
}
void full_information_and_gradient() {
    auto r=source();Options o;o.huber=1e8;
    auto factor=condense_visual_motion(r,o,"full");Graph graph=r.graph;graph.motion=factor;
    const auto model=linearize(graph,o);
    check((model.H-r.information).norm()/r.information.norm()<1e-7,"full compression lost window correlations or coordinate transport");
    check((model.g-r.gradient).norm()<1e-7,"compression silently discarded the unfinished visual gradient");
    check(model.H.block<6,6>(0,6).norm()>1.,"cross-frame correlations must not become independent pair factors");
    Landmark p;p.point={0.,0.,4.};p.pixels={{1,{0.,0.}},{2,{0.,0.}}};graph.landmarks.push_back(p);
    bool rejected=false;try{linearize(graph,o);}catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"raw observations and their compressed factor were double counted");
}
void marginalize_not_condition() {
    Options o;Result r;r.graph.begin=0;r.graph.end=2;r.graph.poses={Pose(),Pose()};
    Vec6 d;d.head<3>().setConstant(o.rotation_scale);d.tail<3>().setConstant(o.translation_scale);
    for(double coupling:{1.,1e-7}) {
        Eigen::MatrixXd a=Eigen::MatrixXd::Zero(2,6);a(0,0)=coupling;a(0,3)=1.;a(1,4)=1.;
        r.information=d.cwiseInverse().asDiagonal()*a.transpose()*a*d.cwiseInverse().asDiagonal();r.gradient=Vec6::Zero();
        const auto factor=condense_visual_motion(r,o,"translation");
        check(factor.sqrt_information.rows()==1,"free uncertain rotation must remove its coupled translation constraint");
        check(factor.sqrt_information.col(3).norm()<1e-6,"marginal translation inherited a frozen rotation");
        check(factor.sqrt_information.leftCols(3).norm()==0.,"translation-only factor contains a direct rotation prior");
    }
    Eigen::MatrixXd a=Eigen::MatrixXd::Zero(2,6);a(0,3)=a(0,5)=1.;a(1,4)=1.;
    r.information=d.cwiseInverse().asDiagonal()*a.transpose()*a*d.cwiseInverse().asDiagonal();
    const auto factor=condense_visual_motion(r,o,"xy");
    check(factor.sqrt_information.rows()==1&&factor.sqrt_information.col(3).norm()<1e-6,"XY must marginalize vertical uncertainty as well as rotation");
}
void async_icp_jacobian() {
    Options o;o.huber=1e8;auto r=source();Graph graph=r.graph;
    graph.calibration.body_lidar=Pose(gtsam::Rot3::RzRyRx(.1,-.05,.08),{.2,.1,1.3});
    const TimeSupport a{1,2,-.12,true},b{2,3,.4,false};
    const auto relative=timed_pose(graph.poses,a).compose(graph.calibration.body_lidar).between(timed_pose(graph.poses,b).compose(graph.calibration.body_lidar));
    auto scan=synthetic_icp(relative,10.*Mat6::Identity());scan.first_support=a;scan.second_support=b;graph.scans.push_back(scan);
    Vec6 error;error<<.001,-.002,.001,.01,-.005,.003;graph.poses[2]=graph.poses[2].compose(Pose::Expmap(error));
    const auto residual=[&](const Graph& g){return icp_residual(scan,timed_pose(g.poses,a).compose(g.calibration.body_lidar).between(timed_pose(g.poses,b).compose(g.calibration.body_lidar))).first;};
    Eigen::MatrixXd j(6,12);constexpr double epsilon=1e-6;
    for(int k=0;k<12;++k) {
        Graph plus=graph,minus=graph;Vec6 dx=Vec6::Zero();dx[k%6]=epsilon;
        plus.poses[2+k/6]=graph.poses[2+k/6].compose(Pose::Expmap(dx));minus.poses[2+k/6]=graph.poses[2+k/6].compose(Pose::Expmap(-dx));
        j.col(k)=(residual(plus)-residual(minus))/(2.*epsilon);
    }
    const auto model=linearize(graph,o);
    check((model.H-j.transpose()*j).norm()/model.H.norm()<1e-7,"direct ICP asynchronous/lever-arm Jacobian mismatch");
    check((model.g-j.transpose()*residual(graph)).norm()<1e-7,"direct ICP gradient mismatch");
}
void metric_translation_and_icp_share_the_same_pose() {
    Options o;const Pose truth(gtsam::Rot3::RzRyRx(.02,-.01,0.),{.3,.02,.01});
    Result visual;visual.graph.begin=0;visual.graph.end=2;visual.graph.poses={Pose(),truth};
    visual.information=Mat6::Zero();visual.information.bottomRightCorner<3,3>()=400.*Eigen::Matrix3d::Identity();visual.gradient=Vec6::Zero();
    Graph graph=visual.graph;graph.motion=condense_visual_motion(visual,o,"translation");
    graph.poses[1]=Pose(gtsam::Rot3(),{.5,-.02,.04});
    Eigen::MatrixXd a=Eigen::MatrixXd::Zero(3,6);a(0,0)=a(1,1)=100.;a(2,5)=20.;
    graph.scans.push_back(synthetic_icp(truth,a));
    const auto result=solve(graph,o);
    check((result.graph.poses[1].translation()-truth.translation()).norm()<1e-4,"metric translation did not constrain the joint ICP solve");
    check(icp_residual(graph.scans[0],result.graph.poses[1]).first.norm()<1e-4,"ICP tilt/height did not update alongside metric displacement");
    check(result.rank==5,"translation plus two tilt directions must not invent a sixth observed direction");
}
void compressed_monocular_scale_stays_unobserved() {
    Options o;Result r;r.graph.begin=0;r.graph.end=2;r.graph.poses={Pose(),Pose(gtsam::Rot3(),{.2,.04,.01})};
    const Eigen::Vector3d axis=r.graph.poses[1].translation().normalized();
    r.information=10000.*Mat6::Identity();r.information.bottomRightCorner<3,3>()=10000.*(Eigen::Matrix3d::Identity()-axis*axis.transpose());r.gradient=Vec6::Zero();
    Graph graph=r.graph;graph.motion=condense_visual_motion(r,o,"full");
    graph.poses[1]=Pose(gtsam::Rot3(),2.*r.graph.poses[1].translation());
    check(graph.motion->sqrt_information.rows()==5&&linearize(graph,o).cost<1e-10,"compressed visual motion invented a metric scale observation");
}
void compressed_motion_keeps_source_association_domain() {
    Options o;o.huber=1e8;Result source;source.graph.begin=0;source.graph.end=2;
    source.graph.poses={Pose(),Pose()};source.graph.calibration.K<<300,0,0,0,300,0,0,0,1;
    source.information=400.*Mat6::Identity();source.gradient=Vec6::Zero();source.gradient[3]=-40.;
    RangeObservation range;range.frame=1;range.scan=0;range.support={0,0,0.,false};
    range.raw_point={0.,0.,4.};range.pixel={0.,0.};range.range=4.;
    Landmark point;point.range=range;source.graph.landmarks.push_back(point);
    Graph graph=source.graph;graph.landmarks.clear();graph.motion=condense_visual_motion(source,o,"full");
    check(graph.motion->association_guards.size()==1,"compression lost source association validity");
    const auto model=linearize(graph,o);
    check(model.ranges==0&&model.points.empty(),"association guard must not count range evidence twice");
    check((model.H-source.information).norm()<1e-5,"association guard changed compressed information");
    const auto result=solve(graph,o);
    check(range_domain_valid(range,result.graph.poses,graph.calibration,o),"compressed factor stepped outside its source observation domain");
    check(result.graph.poses[1].x()>.015&&result.graph.poses[1].x()<.026667,"domain must allow a valid partial step and reject the unsupported 0.1 m extrapolation");
    source.information.setZero();source.gradient.setZero();
    check(condense_visual_motion(source,o,"full").association_guards.empty(),"discarded visual evidence must not block ICP through stale guards");
}
}
int main(){try{full_information_and_gradient();marginalize_not_condition();async_icp_jacobian();metric_translation_and_icp_share_the_same_pose();compressed_monocular_scale_stays_unobserved();compressed_motion_keeps_source_association_domain();std::cout<<"motion compression and direct ICP tests passed\n";return 0;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
