#include "fixtures.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace tracking;
namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

Graph image_graph(const Pose& second, bool optical_axis_only) {
    Graph graph;
    graph.begin=0; graph.end=2; graph.poses={Pose(),second};
    graph.calibration.K << 400,0,320, 0,400,200, 0,0,1;
    for (int index=0; index<80; ++index) {
        Landmark point; point.id=index;
        point.point=optical_axis_only ? Eigen::Vector3d(0,0,4.+.07*index) :
            Eigen::Vector3d(-1.4+.35*(index%9),-.9+.3*(index%7),4.+.17*(index%11));
        for (int frame=0; frame<2; ++frame)
            point.pixels.push_back({frame,project(graph.poses[frame].transformTo(point.point),graph.calibration.K)});
        graph.landmarks.push_back(point);
    }
    return graph;
}

ScanConstraint partial_scan(const Pose& measurement, int axis, double inverse_sigma) {
    Eigen::MatrixXd information=Eigen::MatrixXd::Zero(1,6);information(0,axis)=inverse_sigma;
    return synthetic_icp(measurement,information);
}

Options fusion_options() {
    Options options;
    options.use_ranges=false; options.use_scans=true;
    options.pixel_sigma=.2; options.iterations=15;
    return options;
}

void strong_wrong_lidar_must_not_override_correct_visual() {
    const Pose truth(gtsam::Rot3(),Eigen::Vector3d(.2,0,0));
    Graph graph=image_graph(truth,false);
    Vec6 bias=Vec6::Zero(); bias[0]=.04;
    graph.scans.push_back(partial_scan(truth.compose(Pose::Expmap(bias)),0,2000.));
    const auto options=fusion_options();
    // The independent image observations are exactly at their optimum. A
    // one-sided LiDAR bias is still a disagreement, even when g_visual == 0.
    const auto visual=schur(linearize(graph,options,false,false));
    require(visual.g.norm()<1e-8,"fixture must start at the visual optimum");
    const auto result=solve(graph,options);
    const Vec6 error=Pose::Logmap(truth.between(result.graph.poses[1]));
    std::cout << "biased L: roll drift=" << error[0]
              << " rad, rank=" << result.rank << ", source conflicts=" << result.source_conflicts
              << ", reason=" << result.reason << '\n';
    require(std::abs(error[0])<1e-5,
            "a strong biased LiDAR factor moved a correct visual pose before conflict rejection");
    require(result.latest_rank<6,
            "an unresolved source disagreement must not be reported as fully supported motion");
    require(result.source_conflicts>0,"biased LiDAR must be reported as source disagreement, not only weak geometry");
}

void strong_wrong_visual_must_not_be_silently_trusted() {
    const Pose truth(gtsam::Rot3(),Eigen::Vector3d(.2,0,0));
    Vec6 bias=Vec6::Zero(); bias[0]=.04;
    // All tracks consistently follow the same erroneous visual rotation. Track
    // leave-out alone cannot find this common-mode image-model bias.
    Graph graph=image_graph(truth.compose(Pose::Expmap(bias)),false);
    graph.poses[1]=truth;
    graph.scans.push_back(partial_scan(truth,0,2000.));
    const auto result=solve(graph,fusion_options());
    const Vec6 error=Pose::Logmap(truth.between(result.graph.poses[1]));
    std::cout << "biased V: roll drift=" << error[0]
              << " rad, rank=" << result.rank << ", source conflicts=" << result.source_conflicts
              << ", reason=" << result.reason << '\n';
    // The estimator is not told which modality is correct. The acceptance
    // criterion is an explicit disagreement, not recovery of the hidden truth.
    require(result.source_conflicts>0,"a consistent but biased visual source must still be checked against LiDAR");
    require(result.latest_rank<6,"unresolved visual-LiDAR disagreement must not be promoted to full support");
}

void reliable_partial_lidar_can_fill_a_visual_null_direction() {
    const Pose truth(gtsam::Rot3::Rz(.03),Eigen::Vector3d::Zero());
    Graph graph=image_graph(truth,true);
    graph.poses[1]=Pose(gtsam::Rot3::Rz(-.01),Eigen::Vector3d::Zero());
    graph.scans.push_back(partial_scan(truth,2,100.));
    const auto options=fusion_options();
    const auto visual=schur(linearize(graph,options,false,false));
    require(std::abs(visual.H(2,2))<1e-9,"optical-axis-only visual points must not observe yaw");
    const auto result=solve(graph,options);
    const Vec6 error=Pose::Logmap(truth.between(result.graph.poses[1]));
    std::cout << "partial L fills visual null: yaw error=" << error[2]
              << " rad, rank=" << result.rank << ", reason=" << result.reason << '\n';
    // Direct point residuals and the exactly zero-parallax landmark gauge have
    // a numerical stopping floor; require <1% of this factor's 0.01 rad sigma.
    require(std::abs(error[2])<1e-4,"reliable partial LiDAR did not recover visually unobserved yaw");
    require(result.latest_rank<6,"one recovered direction must not manufacture full observability");
    require(result.source_conflicts==0,"a geometrically missing visual direction is not a source conflict");
}

void common_weak_directions_remain_unclaimed() {
    Graph graph=image_graph(Pose(),true);
    graph.poses[1]=Pose(gtsam::Rot3::Rz(.2),Eigen::Vector3d(0,0,.02));
    graph.scans.push_back(partial_scan(Pose(),0,100.));
    const Pose initial=graph.poses[1];
    const auto result=solve(graph,fusion_options());
    const Vec6 change=Pose::Logmap(initial.between(result.graph.poses[1]));
    std::cout << "common null: yaw update=" << change[2] << ", z update=" << change[5]
              << ", rank=" << result.rank << ", reason=" << result.reason << '\n';
    require(result.latest_rank<6,"common weak directions must not become full-rank confidence");
    require(result.source_conflicts==0,"jointly weak geometry must not be labelled contradictory sensors");
    require(std::abs(change[2])<1e-8&&std::abs(change[5])<1e-8,
            "jointly unobserved yaw/depth must retain an explicitly uncertain initial value");
}

void one_bad_icp_mode_does_not_downweight_other_modes() {
    Graph graph;graph.begin=0;graph.end=2;graph.poses={Pose(),Pose()};
    Eigen::MatrixXd information=Eigen::MatrixXd::Zero(2,6);
    information(0,0)=100.;information(1,5)=100.;
    Vec6 error=Vec6::Zero();error[5]=1.;auto scan=synthetic_icp(Pose::Expmap(error),information);
    graph.scans.push_back(scan);
    const auto model=linearize(graph,fusion_options());
    require(model.H(0,0)>9999.,"an outlying Z mode suppressed the independent zero-residual tilt mode");
    require(model.H(5,5)<200.,"outlying ICP direction did not receive its own robust weight");
}

void invalid_visual_observation_does_not_veto_lidar() {
    Graph graph;graph.begin=0;graph.end=2;graph.poses={Pose(),Pose()};
    Landmark bad;bad.point={0.,0.,-1.};bad.pixels={{0,{320.,200.}},{1,{320.,200.}}};graph.landmarks.push_back(bad);
    const Pose truth(gtsam::Rot3::Rz(.03),Eigen::Vector3d::Zero());
    graph.scans.push_back(partial_scan(truth,2,100.));
    const auto result=solve(graph,fusion_options());
    require(result.removed_landmarks==1&&result.iterations>0,"bad landmark vetoed usable ICP");
    require(std::abs(Pose::Logmap(truth.between(result.graph.poses[1]))[2])<1e-5,"ICP-only supported direction was not recovered");
    require(result.latest_rank==1,"one usable modality must not manufacture five missing motion directions");
}

void spatially_inconsistent_visual_information_is_reduced() {
    const Pose truth(gtsam::Rot3(),Eigen::Vector3d(.2,0,0));
    auto graph=image_graph(truth,false);
    for(auto& p:graph.landmarks)if(p.pixels[0].uv.x()<320.&&p.pixels[0].uv.y()<200.)
        p.pixels[1].uv+=Eigen::Vector2d(5.,-4.);
    auto options=fusion_options();options.use_scans=false;
    const auto result=solve(graph,options);double retained=result.visual_min_retention;
    for(const auto& step:result.steps)retained=std::min(retained,step.visual_min_retention);
    require(retained<.9,"spatially inconsistent visual proposals retained all directional information");
    require(result.visual_rank>0&&result.iterations>0,"one bad image region must not veto all visual information");
}

void one_conflicting_direction_is_not_diluted_by_agreeing_directions() {
    const Pose truth(gtsam::Rot3(),Eigen::Vector3d(.2,0,0));
    auto graph=image_graph(truth,false);auto options=fusion_options();options.huber=1e8;options.iterations=1;
    Vec6 d;d.head<3>().setConstant(options.rotation_scale);d.tail<3>().setConstant(options.translation_scale);
    const auto visual=schur(linearize(graph,options,false,false));
    Eigen::SelfAdjointEigenSolver<Mat6> e(d.asDiagonal()*visual.H*d.asDiagonal());
    // One 3.5-sigma innovation among five jointly supported modes. Summing
    // squared innovations and comparing against 9*dimension incorrectly hides it.
    const Vec6 bias=d.asDiagonal()*e.eigenvectors().col(5)*(3.5*std::sqrt(2./e.eigenvalues()[5]));
    Eigen::MatrixXd information(5,6);
    for(int k=1;k<6;++k)information.row(k-1)=std::sqrt(e.eigenvalues()[k])*e.eigenvectors().col(k).cwiseQuotient(d).transpose();
    auto scan=synthetic_icp(truth.compose(Pose::Expmap(bias)),information);
    graph.scans.push_back(scan);const auto result=solve(graph,options);
    bool detected=result.source_conflicts>0;for(const auto& s:result.steps)detected=detected||s.source_conflicts>0;
    require(detected,"agreement in other modes concealed a >3-sigma directional conflict");
}
}

int main() {
    int failures=0;
    for (const auto& test : {strong_wrong_lidar_must_not_override_correct_visual,
                            strong_wrong_visual_must_not_be_silently_trusted,
                            reliable_partial_lidar_can_fill_a_visual_null_direction,
                            common_weak_directions_remain_unclaimed,
                            one_bad_icp_mode_does_not_downweight_other_modes,
                            invalid_visual_observation_does_not_veto_lidar,
                            spatially_inconsistent_visual_information_is_reduced,
                            one_conflicting_direction_is_not_diluted_by_agreeing_directions}) {
        try { test(); }
        catch (const std::exception& error) { ++failures; std::cerr << "fusion test: " << error.what() << '\n'; }
    }
    return failures ? 1 : 0;
}
