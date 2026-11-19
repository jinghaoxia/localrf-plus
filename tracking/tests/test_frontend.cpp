#include "tracking/core.hpp"

#include <Eigen/LU>
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
using namespace tracking;
void check(bool condition,const char* message) {
    if(!condition) throw std::runtime_error(message);
}
void near(double actual,double expected,double tolerance,const char* message) {
    check(std::abs(actual-expected)<=tolerance,message);
}
template<class Callable> void throws(Callable call,const char* message) {
    bool rejected=false;
    try {call();} catch(const std::exception&) {rejected=true;}
    check(rejected,message);
}
struct TemporaryDirectory {
    std::filesystem::path path=std::filesystem::temp_directory_path()/
        ("tracking_frontend_test_"+std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    TemporaryDirectory() {std::filesystem::create_directories(path);}
    ~TemporaryDirectory() {std::error_code error;std::filesystem::remove_all(path,error);}
};
void text(const std::filesystem::path& path,const std::string& contents) {
    std::ofstream out(path);out<<contents;
    check(static_cast<bool>(out),"test file creation failed");
}
const std::string pcd_header="VERSION .7\nFIELDS intensity z y x\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 3\nHEIGHT 1\nVIEWPOINT 900 800 700 0 0 0 1\nPOINTS 3\n";
void test_pcd(const std::filesystem::path& root) {
    text(root/"ascii.pcd",pcd_header+"DATA ascii\n10 3 2 1\n11 nan 4 5\n12 6 5 4\n");
    auto points=read_pcd(root/"ascii.pcd");
    check(points.size()==2 && points[0].id==0 && points[1].id==2,"ASCII must preserve raw record IDs after NaN filtering");
    check(points[0].xyz.isApprox(Eigen::Vector3d(1,2,3)),"ASCII must respect XYZ field offsets and ignore VIEWPOINT");
    {
        std::ofstream out(root/"binary.pcd",std::ios::binary);
        out<<pcd_header<<"DATA binary\n";
        const float values[12]={10,3,2,1,11,std::numeric_limits<float>::quiet_NaN(),4,5,12,6,5,4};
        out.write(reinterpret_cast<const char*>(values),sizeof(values));
    }
    const auto binary=read_pcd(root/"binary.pcd");
    check(binary.size()==2 && binary[1].id==2 && binary[1].xyz.isApprox(points[1].xyz),"binary decoding must match ASCII and keep source IDs");
    text(root/"truncated.pcd",pcd_header+"DATA ascii\n10 3 2 1\n");
    throws([&]{read_pcd(root/"truncated.pcd");},"truncated PCD must fail");
}
void test_dataset(const std::filesystem::path& root) {
    std::filesystem::create_directories(root/"meta");
    std::filesystem::create_directories(root/"images");
    std::filesystem::create_directories(root/"pcd");
    text(root/"meta/calib.yaml",R"(left_camera:
  width: 320
  height: 200
  K: [[200, 0, 159], [0, 210, 99], [0, 0, 1]]
  D: [0, 0, 0, 0, 0]
camera_to_body:
  T_body_cam: [[1, 0, 0, 0.2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
lidar_to_body:
  T_body_lidar: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
time:
  origin_utc_us: 1000000
pcd_indexing: output_index
source_world_anchor: {untrusted_pose: [nan, nan, nan]}
)");
    const std::string header="output_index,camera_index,lidar_index,camera_utc_us,lidar_utc_us,lidar_minus_camera_us\n";
    const std::string first="0,10,20,1093057,1000000,-93057\n";
    const std::string second="1,11,21,1593057,1500000,-93057\n";
    text(root/"meta/pairs.csv",header+first+second);
    for(const auto* name:{"00000","00001"}) {
        cv::imwrite((root/"images"/(std::string(name)+".png")).string(),cv::Mat(200,320,CV_8U,cv::Scalar(127)));
        text(root/"pcd"/(std::string(name)+".pcd"),pcd_header+"DATA ascii\n10 3 2 1\n11 5 4 3\n12 6 5 4\n");
    }
    const auto data=load_dataset(root,2);
    check(data.pairs.size()==2 && data.full_count==2,"dataset pair count");
    near(data.calibration.K(0,0),400,1e-12,"horizontal intrinsic scale");
    near(data.calibration.K(1,1),420,1e-12,"independent vertical focal length");
    near(data.calibration.K(0,2),318.5,1e-12,"OpenCV half-pixel resize convention");
    near(data.calibration.K(1,2),198.5,1e-12,"OpenCV vertical pixel center");
    near(data.calibration.body_camera.translation().x(),.2,1e-12,"static extrinsic translation");
    const auto packet=data.read(0);
    check(packet.image.cols==640 && packet.image.rows==400 && packet.points[0].xyz.isApprox(Eigen::Vector3d(1,2,3)),"packet reads resized image and raw sensor XYZ");
    write_tum(root/"trajectory.tum",data,{Pose(),Pose(gtsam::Rot3(),Eigen::Vector3d(1,2,3))});
    std::ifstream tum(root/"trajectory.tum");double stamp,tx,ty,tz,qx,qy,qz,qw;
    tum>>stamp>>tx>>ty>>tz>>qx>>qy>>qz>>qw;
    near(stamp,.093057,1e-9,"TUM preserves integer-origin camera time");
    near(tx,0,1e-12,"TUM ignores source-world anchor");near(qw,1,1e-12,"TUM quaternion xyzw");
    tum>>stamp>>tx>>ty>>tz>>qx>>qy>>qz>>qw;
    near(tz,3,1e-12,"TUM preserves metric body translation");
    throws([&]{write_tum(root/"trajectory.tum",data,{Pose()});},"TUM must not overwrite existing runs");
    text(root/"meta/pairs.csv",header+first+second+"2,12,22,1593057,2000000,406943\n");
    throws([&]{load_dataset(root,2);},"invalid full pair table must fail even outside selected prefix");
    text(root/"meta/pairs.csv",header+first+"1,11,21,1593057,1500000,-93056\n");
    throws([&]{load_dataset(root,2);},"integer timestamp difference must match exactly");
    text(root/"meta/pairs.csv",header+first+second);
    const auto front=build_frontend(data,Options());
    check(front.initialized[0] && !front.initialized[1] && front.pnp_inliers[1]==0,
          "textureless input must explicitly report metric initialization failure");
    check(front.reason=="metric_initialization_failed_at_1","initialization failure reason");
}
void test_pnp_time_gap(const std::filesystem::path& root) {
    // A static textured scene, with one valid metric scan followed by gaps.
    // Old track IDs survive all gaps, so expiry must use the measurement age.
    Dataset data;
    data.directory=root;
    auto& c=data.calibration;
    c.width=c.image_width=160; c.height=c.image_height=120;
    c.K<<140,0,80,0,140,60,0,0,1;
    data.pairs={{0,0,0},{1,500000,700000},{2,1500000,1300000},
                {3,2000000,2200000},{4,3000000,2800000},{5,3500000,3500000}};
    std::filesystem::create_directories(root/"images");
    std::filesystem::create_directories(root/"pcd");
    cv::Mat image(c.height,c.width,CV_8U);
    cv::RNG(71).fill(image,cv::RNG::UNIFORM,0,256);
    for(const auto& pair:data.pairs) {
        std::ostringstream stem;stem<<std::setfill('0')<<std::setw(5)<<pair.index;
        cv::imwrite((root/"images"/(stem.str()+".png")).string(),image);
        std::ofstream scan(root/"pcd"/(stem.str()+".pcd"));
        const int count=pair.index==0?c.width*c.height*2:0;
        scan<<"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH "<<count
            <<"\nHEIGHT 1\nPOINTS "<<count<<"\nDATA ascii\n";
        if(pair.index==0) for(int y=0;y<c.height;++y) for(int x=0;x<c.width;++x) {
            Eigen::Vector3d point((x-80)/140.,(y-60)/140.,1.);
            point=3.*point.normalized();
            for(int pool=0;pool<2;++pool) scan<<point.transpose()<<'\n';
        }
    }
    Options o;
    o.pnp_window_fallback=false;
    const auto direct=build_frontend(data,o);
    check(direct.initialized[1] && !direct.initialized[2],"time gap removes direct metric initialization");
    o.pnp_window_fallback=true;
    const auto recovered=build_frontend(data,o,true);
    for(int i=2;i<=4;++i) {
        const auto& s=recovered.pnp_stats[i];
        check(!s.direct.time_supported && !s.direct.projected && !s.direct_candidates,
              "time rejection precedes projection and PnP");
        check(recovered.initialized[i] && s.used_history && s.history_candidates>=12,
              "continuous inlier tracks with valid recent depth must recover metric PnP");
        check(recovered.history_matches.at(i).size()==static_cast<std::size_t>(s.history_candidates),
              "captured fallback must preserve the actual candidate set");
        for(const auto& m:recovered.history_matches.at(i)) {
            const auto point=rebuild_history_point(m.range,recovered.initial,0,i,data.calibration,o);
            check(point && point->isApprox(m.cached_world,1e-10),"unmodified history must reproduce the cached point");
        }
        check(recovered.initial[i].translation().norm()<1e-3,"static metric pose must survive the time gap");
    }
    check(!recovered.initialized[5] && !recovered.pnp_stats[5].history_candidates,
          "fallback must not renew or reuse expired metric depth");
    check(recovered.initial[1].matrix().isApprox(direct.initial[1].matrix(),1e-10),
          "available direct PnP must be preserved");
}
Dataset synthetic_data() {
    Dataset data;data.calibration.K<<100,0,320,0,120,200,0,0,1;
    data.calibration.image_width=640;data.calibration.image_height=400;
    data.pairs={{0,1000000,1000000},{1,1500000,1500000},{2,2000000,2000000}};
    return data;
}
Packet surface(const Calibration& c,double center_z=3.) {
    Packet packet;
    const Eigen::Vector2d pixels[]={{320,200},{323,200},{317,200},{320,203},{320,197}};
    for(std::size_t i=0;i<5;++i) {
        const Eigen::Vector3d ray=c.K.inverse()*Eigen::Vector3d(pixels[i].x(),pixels[i].y(),1.);
        packet.points.push_back({2*i,ray*center_z});
    }
    // Pool B deliberately conflicts at exactly the same projected pixel.
    packet.points.push_back({1,Eigen::Vector3d(0,0,1.)});
    return packet;
}
void test_window_history_geometry() {
    auto data=synthetic_data();
    data.calibration.body_lidar=Pose(gtsam::Rot3(),Eigen::Vector3d(0,0,.25));
    const auto& c=data.calibration;
    RangeObservation r;
    r.frame=r.scan=1; r.pixel={320,200}; r.raw_point={0,0,3}; r.range=3.;
    r.support={0,1,.5,false};
    Options o;
    std::vector<Pose> poses(3);
    const auto original=rebuild_history_point(r,poses,0,2,c,o);
    check(original && original->isApprox(Eigen::Vector3d(0,0,3.25)),"use asynchronous LiDAR centre and metric range");
    Pose rigid(gtsam::Rot3::RzRyRx(.2,-.1,.3),Eigen::Vector3d(.5,-.2,.8));
    for(auto& pose:poses) pose=rigid;
    const auto aligned=rebuild_history_point(r,poses,0,2,c,o);
    check(aligned && aligned->isApprox(rigid.transformFrom(*original),1e-10),"common world transform must commute with reconstruction");
    poses[0]=rigid.compose(Pose(gtsam::Rot3(),Eigen::Vector3d(0,0,.08)));
    const auto changed=rebuild_history_point(r,poses,0,2,c,o);
    check(changed && changed->isApprox(rigid.transformFrom(Eigen::Vector3d(0,0,3.29)),1e-10),
          "different historical corrections must change the interpolated metric point");
    check(!rebuild_history_point(r,poses,1,2,c,o) && !rebuild_history_point(r,poses,0,1,c,o),
          "expired or not-yet-observed support cannot enter history PnP");
    poses[0]=rigid.compose(Pose(gtsam::Rot3(),Eigen::Vector3d(.5,0,0)));
    check(!rebuild_history_point(r,poses,0,2,c,o),"reject an old echo that has left the pixel domain");
}
void test_guide_car() {
    const Pose extrinsic(gtsam::Rot3::Yaw(.2),Eigen::Vector3d(0,0,1.29));
    std::vector<RawPoint> points;
    auto add=[&](double x,double y,double height) {
        const auto id=2*points.size()+3;
        points.push_back({id,extrinsic.transformTo(Eigen::Vector3d(x,y,.1*y+height))});
        return id;
    };
    for(double x:{4.2,5.2}) {
        for(int i=0;i<20;++i) for(int side:{-1,1}) add(x,side*(3.+i*.02),0.);
    }
    add(4.6,.1,0.);
    check(guide_car_returns(points,extrinsic).empty(),"sloping ground must remain available");
    std::vector<std::size_t> expected;
    for(int i=0;i<6;++i) for(int j=0;j<8;++j)
        expected.push_back(add(4.30+i*.12,-.40+j*.11,.5+.1*i));
    expected.push_back(add(4.55,.15,.17));
    add(4.65,-1.65,.4);
    check(guide_car_returns(points,extrinsic)==expected,"isolate raised compact cluster in body frame and keep low body echo IDs");
}
void test_association() {
    auto data=synthetic_data();Options options;
    std::vector<Pose> poses(3);
    std::vector<Packet> packets(3,surface(data.calibration));
    const std::vector<Eigen::Vector2d> pixels={{320,200},{320,200},{500,100}};
    auto ranges=associate_ranges(data,packets,poses,0,pixels,0,3,options);
    check(ranges[0].has_value() && !ranges[1] && !ranges[2],"raw ID must have unique narrow-radius owner");
    check(ranges[0]->raw_id==0 && ranges[0]->neighbors==5,"pool B must not enter selection or uncertainty statistics");
    near(ranges[0]->range,3.,1e-12,"range is original radial measurement");
    check(ranges[0]->sigma>=options.range_floor,"range uncertainty floor");
    check(range_domain_valid(*ranges[0],poses,data.calibration,options),"valid range domain");
    for(const auto& p:packets[0].points) packets[0].pnp_excluded_ids.push_back(p.id);
    std::sort(packets[0].pnp_excluded_ids.begin(),packets[0].pnp_excluded_ids.end());
    check(!associate_ranges(data,packets,poses,0,pixels,0,3,options)[0],"excluded echoes must not support a metric landmark");
    packets[0].pnp_excluded_ids.clear();
    packets[0].points[1].xyz*=1.2;
    check(!associate_ranges(data,packets,poses,0,{{320,200}},0,3,options)[0],"radial foreground/background jump must reject");
    packets[0]=surface(data.calibration);
    packets[0].points.erase(packets[0].points.begin()+2,packets[0].points.end());
    check(!associate_ranges(data,packets,poses,0,{{320,200}},0,3,options)[0],"two echoes cannot establish stable local support");
    packets[0]=surface(data.calibration);
    data.pairs[0].lidar_us=1250000;
    ranges=associate_ranges(data,packets,poses,0,{{320,200}},0,3,options);
    check(ranges[0].has_value() && ranges[0]->support.a==0 && ranges[0]->support.b==1,
          "scan association must carry its real interpolation support");
    auto moved=poses;moved[1]=Pose(gtsam::Rot3(),Eigen::Vector3d(.2,0,0));
    check(!range_domain_valid(*ranges[0],moved,data.calibration,options),"trial geometry leaving the raw echo's pixel domain must reject");
    data.pairs[0].lidar_us=3000000;
    check(!associate_ranges(data,packets,poses,0,{{320,200}},0,3,options)[0],"unsupported future scan must not be clamped to endpoint");
}
void test_landmarks() {
    const auto data=synthetic_data();Options options;Frontend front;
    front.packets={surface(data.calibration),Packet(),Packet()};
    const std::vector<Pose> poses={Pose(),Pose(gtsam::Rot3(),Eigen::Vector3d(.1,0,0)),
        Pose(gtsam::Rot3(),Eigen::Vector3d(.2,0,0))};
    const Eigen::Vector3d points[]={Eigen::Vector3d(0,0,3),Eigen::Vector3d(2,1,4)};
    for(std::size_t id=0;id<2;++id) {
        Track track;track.id=id;
        for(int frame=0;frame<3;++frame)
            track.pixels.push_back({frame,project(poses[frame].transformTo(points[id]),data.calibration.K)});
        front.tracks.push_back(track);
    }
    auto landmarks=make_landmarks(data,front,poses,0,3,options);
    check(landmarks.size()==2,"triangulatable pure visual landmarks must survive outside LiDAR coverage");
    bool found_range=false,found_visual=false;
    for(const auto& landmark:landmarks) {
        check(landmark.point.isApprox(points[landmark.id],1e-7),"ray sphere and pure visual triangulation must preserve metric coordinates");
        if(landmark.id==0) found_range=landmark.range.has_value();
        if(landmark.id==1) found_visual=!landmark.range.has_value();
    }
    check(found_range && found_visual,"landmark range provenance");
    const auto clipped=make_landmarks(data,front,poses,1,3,options);
    check(clipped.size()==2,"active-window clipping preserves pure visual tracks");
    for(const auto& landmark:clipped)
        check(!landmark.range && landmark.pixels.front().frame==1,"old observations and ranges must not leak into active window");
    const std::vector<Pose> static_poses(3);
    Frontend zero_parallax;zero_parallax.packets.resize(3);
    zero_parallax.tracks={{0,{{0,Eigen::Vector2d(400,220)},{1,Eigen::Vector2d(400,220)}}}};
    check(make_landmarks(data,zero_parallax,static_poses,0,3,options).empty(),"zero-parallax visual tracks must not invent a metric point");
}
void test_range_refresh() {
    auto data=synthetic_data();data.pairs[0].lidar_us=1250000;
    Options options;Frontend front;front.packets={surface(data.calibration),Packet(),Packet()};
    Graph graph;graph.begin=0;graph.end=3;graph.calibration=data.calibration;graph.poses.resize(3);
    const std::vector<Pixel> pixels={{0,{320,200}},{1,{320,200}},{2,{320,200}}};
    // These are optimized point values, deliberately different from a fresh
    // ray-sphere initializer. Reassociation must never replace them.
    graph.landmarks={{71,{.12,-.02,3.07},pixels,std::nullopt},
                     {91,{-.08,.03,3.12},pixels,std::nullopt}};
    const auto original=graph.landmarks;
    check(refresh_ranges(graph,data,front,options)==1,"refresh must assign an echo only once across competing tracks");
    check(graph.landmarks[0].range && graph.landmarks[0].range->raw_id==0 && !graph.landmarks[1].range,
          "refresh must preserve unique raw echo ownership");
    check(refresh_ranges(graph,data,front,options)==0,"unchanged ownership is not a changed association");
    const auto old=*graph.landmarks[0].range;
    graph.poses[1]=Pose(gtsam::Rot3(),Eigen::Vector3d(.18,0,0));
    check(!range_domain_valid(old,graph.poses,data.calibration,options),"synthetic motion must invalidate the old echo domain");
    check(refresh_ranges(graph,data,front,options)==1,"changed asynchronous geometry must refresh the echo owner");
    check(graph.landmarks[0].range && graph.landmarks[0].range->raw_id==4 &&
          range_domain_valid(*graph.landmarks[0].range,graph.poses,data.calibration,options),
          "refresh must replace a stale echo with the newly supported owner");
    graph.poses[1]=Pose(gtsam::Rot3(),Eigen::Vector3d(1.,0,0));
    check(refresh_ranges(graph,data,front,options)==1 && !graph.landmarks[0].range,
          "no new nearby echo must remove only the stale range");
    graph.poses[1]=Pose();
    check(refresh_ranges(graph,data,front,options)==1 && graph.landmarks[0].range,
          "a track without range must regain a valid measurement when supported");
    front.packets[2]=surface(data.calibration);
    check(refresh_ranges(graph,data,front,options)==1 && graph.landmarks[0].range->scan==2,
          "refresh must select the lower-sigma observation across frames");
    options.use_ranges=false;
    check(refresh_ranges(graph,data,front,options)==1 && !graph.landmarks[0].range && !graph.landmarks[1].range,
          "disabled ranges must remove all range associations");
    check(refresh_ranges(graph,data,front,options)==0,"disabled empty ranges must be stable");
    check(graph.landmarks.size()==original.size(),"range refresh must not drop visual tracks");
    for(std::size_t index=0;index<original.size();++index) {
        check(graph.landmarks[index].id==original[index].id &&
              graph.landmarks[index].point.isApprox(original[index].point,0.),"range refresh must preserve optimized landmark identity and coordinates");
        check(graph.landmarks[index].pixels.size()==original[index].pixels.size(),"range refresh must preserve every visual observation");
        for(std::size_t j=0;j<original[index].pixels.size();++j)
            check(graph.landmarks[index].pixels[j].frame==original[index].pixels[j].frame &&
                  graph.landmarks[index].pixels[j].uv.isApprox(original[index].pixels[j].uv,0.),"range refresh must not alter pixels");
    }
}
} // namespace
int main() {
    try {
        TemporaryDirectory temporary;
        test_pcd(temporary.path);test_dataset(temporary.path);test_pnp_time_gap(temporary.path/"gap");test_guide_car();test_association();test_window_history_geometry();test_landmarks();test_range_refresh();
        std::cout<<"frontend and data tests passed\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<"frontend test failed: "<<error.what()<<'\n';return 1;
    }
}
