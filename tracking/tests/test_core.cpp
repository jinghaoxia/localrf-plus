#include "tracking/core.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <stdexcept>

using namespace tracking;
namespace {
void require(bool condition,const std::string& message) {if(!condition)throw std::runtime_error(message);}
void time_and_geometry() {
    Options o;std::vector<Pair> pairs={{0,100000,0},{1,600000,650000},{2,1100000,1150000}};
    auto s=time_support(pairs,0,0,3,o);require(s&&s->extrapolated&&std::abs(s->alpha+.2)<1e-12,"bounded start extrapolation");
    require(!time_support(pairs,-200000,0,3,o),"large extrapolation must fail");
    require(!time_support(pairs,650000,0,2,o),"prefix end must not extrapolate");
    require(!time_support(pairs,500000,1,3,o),"moving anchor must not extrapolate");
    s=time_support(pairs,650000,0,3,o);require(s&&s->a==1&&s->b==2&&std::abs(s->alpha-.1)<1e-12,"positive offset support");
    pairs[2].camera_us=1500000;require(!time_support(pairs,800000,0,3,o),"large gap must fail");
    Eigen::Matrix3d k=Eigen::Matrix3d::Identity();Eigen::Vector3d center(.3,0,.4),point(1,0,4);
    auto q=ray_sphere_point(Pose(),{.25,0},k,center,(point-center).norm());
    require(q&&(*q-point).norm()<1e-10,"ray-sphere must preserve lever arm and radial range");
    require(!ray_sphere_point(Pose(),{0,0},k,{10,0,0},1),"no ray-sphere solution");
    bool invalid=false;try {project({0,0,-1},k);}catch(const std::domain_error&){invalid=true;}
    require(invalid,"invalid depth must not be clamped");
}
}
int main(){try{time_and_geometry();std::cout<<"core geometry and time tests passed\n";return 0;}catch(const std::exception& e){std::cerr<<"core test: "<<e.what()<<'\n';return 1;}}
