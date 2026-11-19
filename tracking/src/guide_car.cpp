#include "tracking/core.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace tracking {
std::vector<std::size_t> guide_car_returns(const std::vector<RawPoint>& points, const Pose& body_lidar) {
    // Ground height on either side of each one-metre forward strip. Interpolate
    // across the track so slopes do not look like a raised vehicle.
    constexpr int strips=10;
    constexpr double min_x=2., half_width=2.5, cell=.25;
    struct Sample { std::size_t id; Eigen::Vector3d body; int strip; double height; };
    struct Side { std::vector<double> z; double y_sum=0.; };
    std::array<std::array<Side,2>,strips> sides;
    std::vector<Sample> lane;
    for(const auto& point:points) {
        const auto b=body_lidar.transformFrom(point.xyz);
        if(!b.allFinite() || b.x()<min_x || b.x()>=min_x+strips || std::abs(b.y())>=4.5) continue;
        const int strip=static_cast<int>(b.x()-min_x);
        if(std::abs(b.y())>=half_width) {
            auto& side=sides[strip][b.y()>0];
            side.z.push_back(b.z()); side.y_sum+=b.y();
        } else lane.push_back({point.id,b,strip,0.});
    }
    struct Ground { double y=0.,z=0.,slope=0.; bool valid=false; };
    std::array<Ground,strips> ground;
    for(int i=0;i<strips;++i) {
        auto& s=sides[i];
        if(s[0].z.size()<8 || s[1].z.size()<8) continue;
        for(auto& side:s) {
            std::nth_element(side.z.begin(),side.z.begin()+side.z.size()/2,side.z.end());
        }
        const double y0=s[0].y_sum/s[0].z.size(), y1=s[1].y_sum/s[1].z.size();
        const double z0=s[0].z[s[0].z.size()/2], z1=s[1].z[s[1].z.size()/2];
        ground[i]={y0,z0,(z1-z0)/(y1-y0),true};
    }
    // Connected raised footprint in bird's-eye view. Requiring width, height
    // and multiple returns suppresses isolated poles and low obstacles.
    cv::Mat occupied=cv::Mat::zeros(40,20,CV_8U);
    auto grid=[&](const Eigen::Vector3d& b) {
        return cv::Point(static_cast<int>((b.y()+half_width)/cell),static_cast<int>((b.x()-min_x)/cell));
    };
    for(auto& p:lane) {
        const auto& g=ground[p.strip];
        if(!g.valid) continue;
        p.height=p.body.z()-g.z-g.slope*(p.body.y()-g.y);
        if(p.height>.30 && p.height<2.5) occupied.at<unsigned char>(grid(p.body))=1;
    }
    cv::Mat labels;
    const int count=cv::connectedComponents(occupied,labels,8,CV_32S);
    if(count<=1) return {};
    struct Cluster {
        Eigen::Vector2d lo=Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity());
        Eigen::Vector2d hi=-lo;
        double top=0.; int support=0;
    };
    std::vector<Cluster> clusters(count);
    for(const auto& p:lane) if(p.height>.30 && p.height<2.5) {
        auto& c=clusters[labels.at<int>(grid(p.body))];
        c.lo=c.lo.cwiseMin(p.body.head<2>()); c.hi=c.hi.cwiseMax(p.body.head<2>());
        ++c.support; c.top=std::max(c.top,p.height);
    }
    const Cluster* best=nullptr;
    for(const auto& c:clusters) {
        if(c.support<24 || c.top<.8) continue;
        const auto size=c.hi-c.lo;
        if(size.x()<.25 || size.x()>2.5 || size.y()<.45 || size.y()>1.75) continue;
        if(!best || c.support>best->support) best=&c;
    }
    if(!best) return {};
    std::vector<std::size_t> ids;
    for(const auto& p:lane) {
        if(p.height>.10 && p.height<2.5 &&
           (p.body.head<2>().array()>=best->lo.array()-.20).all() &&
           (p.body.head<2>().array()<=best->hi.array()+.20).all()) ids.push_back(p.id);
    }
    std::sort(ids.begin(),ids.end());
    return ids;
}
} // namespace tracking
