#include "tracking/core.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

namespace {
using namespace tracking;
using Cloud = std::vector<RawPoint>;
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
Vec6 scales(const Options& options) {
    Vec6 d;
    d.head<3>().setConstant(options.rotation_scale);
    d.tail<3>().setConstant(options.translation_scale);
    return d;
}
Cloud numbered(const std::vector<Eigen::Vector3d>& points, std::size_t residue, const Pose& pose = Pose()) {
    Cloud result;
    for (std::size_t i = 0; i < points.size(); ++i)
        result.push_back({4*i + residue, pose.transformFrom(points[i])});
    return result;
}
void report(const char* name, const ScanConstraint& result, const Options& options) {
    std::cout << name << ": " << result.reason << ", rank=" << result.sqrt_information.rows()
              << ", pairs=" << result.pairs << ", cost=" << result.cost << '\n';
    if (result.sqrt_information.rows())
        std::cout << "  normalized information diagonal: "
                  << (result.sqrt_information * scales(options).asDiagonal()).colwise().squaredNorm() << '\n';
}
std::vector<Eigen::Vector3d> rich_points() {
    std::mt19937 generator(71);
    std::uniform_real_distribution<double> random(-1., 1.);
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < 280; ++i) {
        Eigen::Vector3d p(2.8*random(generator), 2.4*random(generator), 4.+1.6*random(generator));
        bool separate = true;
        for (const auto& other : points) if ((other-p).norm() < .27) { separate = false; break; }
        if (separate) points.push_back(p);
    }
    return points;
}
void test_rich_and_domain() {
    Options options;
    Vec6 motion; motion << .012, -.018, .007, .14, -.08, .04;
    const Pose truth = Pose::Expmap(motion);
    const auto points = rich_points();
    const Cloud first = numbered(points, 3), second = numbered(points, 1, truth.inverse());
    Vec6 error; error << .12, -.1, .08, .2, -.2, .15;
    const Pose initial = truth.compose(Pose::Expmap(scales(options).cwiseProduct(error)));
    auto result = scan_constraint(first, second, initial, options);
    report("irregular 3D", result, options);
    check(result.sqrt_information.rows() >= 3, "rich 3D must retain useful scan support, not reject every direction");
    check((result.sqrt_information * Pose::Logmap(result.measurement.between(truth))).norm() < .05,
          "retained right-tangent scan measurement must agree with known metric motion");
    check(Pose::Logmap(truth.between(result.measurement)).norm() < 1e-3,
          "rich 3D registration must recover rotation and translation");
    const Eigen::MatrixXd normalized = result.sqrt_information * scales(options).asDiagonal();
    const Mat6 information = normalized.transpose()*normalized;
    check(information.topRightCorner<3,3>().norm() > .1,
          "scan directional information must retain rotation/translation coupling");
    std::set<std::size_t> unique;
    for (auto id : result.first_ids) check(id%4==3 && unique.insert(id).second, "first scan must consume unique incoming edge pool only");
    unique.clear();
    for (auto id : result.second_ids) check(id%4==1 && unique.insert(id).second, "second scan must consume unique outgoing edge pool only");
    Cloud contaminated_first = first, contaminated_second = second;
    for (std::size_t i = 0; i < 100; ++i) {
        contaminated_first.push_back({4*i, Eigen::Vector3d(1., 0., 2.)});
        contaminated_second.push_back({4*i+2, Eigen::Vector3d(20., 4., 3.)});
    }
    auto unchanged = scan_constraint(contaminated_first, contaminated_second, initial, options);
    check(unchanged.sqrt_information.isApprox(result.sqrt_information, 1e-12) &&
          unchanged.measurement.equals(result.measurement, 1e-12), "pool A must never enter scan fit or uncertainty");

    // Nontrivial body/LiDAR extrinsics check that right increments live in the
    // second scan, not the world or camera frame.
    Calibration calibration;
    Vec6 extrinsic; extrinsic << .2, -.1, .15, .3, -.2, .1;
    calibration.body_lidar = Pose::Expmap(extrinsic);
    Vec6 world; world << -.2, .15, .3, 3., 1., -.5;
    const Pose first_body = Pose::Expmap(world);
    const Pose second_body = first_body.compose(calibration.body_lidar).compose(result.measurement)
        .compose(calibration.body_lidar.inverse());
    result.first = 0; result.second = 1;
    result.first_support = {0,0,0.,false}; result.second_support = {1,1,0.,false};
    std::vector<Packet> packets(2); packets[0].points=first; packets[1].points=second;
    check(scan_domain_valid(result, {first_body,second_body}, calibration, packets, options),
          "scan support domain must include its measurement with body/LiDAR extrinsics");
    Vec6 outside=Vec6::Zero(); outside[3]=1.;
    check(!scan_domain_valid(result, {first_body,second_body.compose(Pose::Expmap(outside))}, calibration, packets, options),
          "scan factor must reject states beyond its supported profile domain");
    auto changed_packets=packets;
    for (auto& p : changed_packets[1].points) p.xyz += Eigen::Vector3d(0.,0.,4.);
    check(!scan_domain_valid(result, {first_body,second_body}, calibration, changed_packets, options),
          "scan domain must recheck original point-set agreement, not only tangent displacement");
}
void test_plane_resampling() {
    Options options;
    // Deliberately rotate the ambiguous surface: no special treatment of Z,
    // roll, or pitch can satisfy this check.
    const Eigen::Matrix3d rotation = gtsam::Rot3::RzRyRx(.38,-.27,.49).matrix();
    std::vector<Eigen::Vector3d> first_points,second_points;
    for (int i=-9; i<=9; ++i) for (int j=-9; j<=9; ++j) {
        first_points.push_back(rotation * Eigen::Vector3d(.16*i,.16*j,3.));
        second_points.push_back(rotation * Eigen::Vector3d(.16*i+.061,.16*j-.043,3.));
    }
    auto result = scan_constraint(numbered(first_points,3),numbered(second_points,1),Pose(),options);
    report("tilted resampled plane",result,options);
    const Eigen::MatrixXd normalized=result.sqrt_information*scales(options).asDiagonal();
    for(int k=0;k<2;++k) {
        Vec6 tangent=Vec6::Zero();tangent.tail<3>()=rotation.col(k);
        std::cout<<"  tangent information "<<k<<": "<<(normalized*tangent).squaredNorm()<<'\n';
        check((normalized*tangent).squaredNorm()<.15,"planar resampling must not create a strong tangential displacement measurement");
    }
    Vec6 yaw=Vec6::Zero();yaw.head<3>()=rotation.col(2);
    check((normalized*yaw).squaredNorm()<.15,"plane normal rotation must remain weak regardless of world axes");
}
void test_stripes_and_repetition() {
    Options options;
    std::vector<Eigen::Vector3d> a,b;
    // Sparse scan lines on an otherwise flat surface: line spacing is sampling,
    // not a physical feature that can constrain between-line translation.
    for(int row=-2;row<=2;++row) for(int i=-35;i<=35;++i) {
        a.emplace_back(.13*i,1.3*row,4.);
        b.emplace_back(.13*i+.049,1.3*row+.25,4.);
    }
    auto stripes=scan_constraint(numbered(a,3),numbered(b,1),Pose(),options);
    report("resampled scan stripes",stripes,options);
    check(stripes.sqrt_information.rows()==0,"scan stripe pattern cannot be treated as surface structure");
    a.clear();b.clear();
    for(int i=-9;i<=9;++i) for(int j=-2;j<=2;++j) for(int k=0;k<3;++k) {
        a.emplace_back(.2*i,.55*j,3.+.6*k);
        b.emplace_back(.2*i+.2,.55*j,3.+.6*k);
    }
    auto repeated=scan_constraint(numbered(a,3),numbered(b,1),Pose(),options);
    report("repeated 3D structure",repeated,options);
    Vec6 alias=Vec6::Zero();alias[3]=options.translation_scale;
    check((repeated.sqrt_information*alias).squaredNorm()<.15,
          "equivalent repeated structure must not certify its ambiguous translation");
}
void test_empty_and_options() {
    Options options;
    check(!options.use_scans,"real default must keep experimental profile scan factors disabled");
    const auto empty=scan_constraint({}, {}, Pose(),options);
    check(empty.sqrt_information.rows()==0 && !empty.reason.empty(),"unsupported scan must expose an explicit failure reason");
    options.rotation_scale=0.;bool rejected=false;
    try {scan_constraint({}, {}, Pose(),options);} catch(const std::invalid_argument&) {rejected=true;}
    check(rejected,"invalid tangent metric must fail explicitly");
}
}
int main() {
    try {
        test_empty_and_options();test_rich_and_domain();test_plane_resampling();test_stripes_and_repetition();
        std::cout<<"scan profile tests passed\n";return 0;
    } catch(const std::exception& error) {
        std::cerr<<"scan profile test failed: "<<error.what()<<'\n';return 1;
    }
}
