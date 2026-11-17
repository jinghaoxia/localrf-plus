#include "tracking/core.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <stdexcept>

using namespace tracking;
namespace {
void require(bool condition,const std::string& message) {if(!condition)throw std::runtime_error(message);}
Graph fixture(bool metric=true,bool extrinsic=false) {
    Graph graph;graph.begin=0;graph.end=3;
    graph.calibration.K<<400,0,320,0,390,200,0,0,1;
    if(extrinsic) {
        graph.calibration.body_camera=Pose(gtsam::Rot3::RzRyRx(.1,-.05,.02),Eigen::Vector3d(.2,.03,.1));
        graph.calibration.body_lidar=Pose(gtsam::Rot3::RzRyRx(-.02,.07,-.01),Eigen::Vector3d(-.1,.04,.15));
    }
    graph.poses={Pose(),Pose(gtsam::Rot3::RzRyRx(.003,-.005,.002),Eigen::Vector3d(.18,.01,.002)),
                 Pose(gtsam::Rot3::RzRyRx(.006,-.01,.004),Eigen::Vector3d(.36,.02,.004))};
    for(int j=0;j<40;++j) {
        Landmark p;p.id=j;p.point={-.9+.23*(j%9),-.6+.3*(j%5),4.+.17*(j%7)};
        for(int f=0;f<3;++f)p.pixels.push_back({f,project(graph.poses[f].compose(graph.calibration.body_camera).transformTo(p.point),graph.calibration.K)});
        if(metric) {
            RangeObservation r;r.scan=0;r.frame=0;r.raw_id=2*j;r.support={0,1,-.12,true};
            Pose sensor=timed_pose(graph.poses,r.support).compose(graph.calibration.body_lidar);
            r.raw_point=sensor.transformTo(p.point);r.range=r.raw_point.norm();r.sigma=.05;
            r.pixel=p.pixels.front().uv;p.range=r;
        }
        graph.landmarks.push_back(p);
    }
    return graph;
}
Eigen::VectorXd residual(const Graph& g,const Options& o) {
    Eigen::VectorXd r(g.landmarks.size()*(6+(o.use_ranges?1:0)));int k=0;
    for(const auto& p:g.landmarks) {
        for(const auto& pixel:p.pixels) {r.segment<2>(k)=(project(g.poses[pixel.frame].compose(g.calibration.body_camera).transformTo(p.point),g.calibration.K)-pixel.uv)/o.pixel_sigma;k+=2;}
        if(o.use_ranges) {const auto& a=*p.range;r[k++]=(timed_pose(g.poses,a.support).compose(g.calibration.body_lidar).transformTo(p.point).norm()-a.range)/a.sigma;}
    }
    return r;
}
Graph perturbed(Graph g) {
    Vec6 d;d<<.0008,-.001,.0006,.008,-.003,.004;
    g.poses[1]=g.poses[1].compose(Pose::Expmap(d));g.poses[2]=g.poses[2].compose(Pose::Expmap(1.4*d));
    for(auto& p:g.landmarks)p.point+=Eigen::Vector3d(.006,-.004,.009);
    return g;
}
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
void derivatives_and_schur() {
    Options o;o.huber=1e8;Graph g=perturbed(fixture(true,true));g.landmarks.resize(3);
    // Include both signs of asynchronous scan time in the same Jacobian check.
    g.landmarks[1].range->support={1,2,.3,false};
    const int nx=12,np=9,n=nx+np;const double eps=1e-6;
    const auto r=residual(g,o);Eigen::MatrixXd j(r.size(),n);
    for(int k=0;k<n;++k) {
        Graph plus=g,minus=g;
        if(k<nx){Vec6 d=Vec6::Zero();d[k%6]=eps;plus.poses[1+k/6]=g.poses[1+k/6].compose(Pose::Expmap(d));minus.poses[1+k/6]=g.poses[1+k/6].compose(Pose::Expmap(-d));}
        else {plus.landmarks[(k-nx)/3].point[(k-nx)%3]+=eps;minus.landmarks[(k-nx)/3].point[(k-nx)%3]-=eps;}
        j.col(k)=(residual(plus,o)-residual(minus,o))/(2*eps);
    }
    const auto l=linearize(g,o);Eigen::MatrixXd h=Eigen::MatrixXd::Zero(n,n);Eigen::VectorXd gradient(n);
    h.topLeftCorner(nx,nx)=l.H;gradient.head(nx)=l.g;
    for(int k=0;k<3;++k){h.block(nx+3*k,nx+3*k,3,3)=l.points[k].H;h.block(0,nx+3*k,nx,3)=l.points[k].cross;h.block(nx+3*k,0,3,nx)=l.points[k].cross.transpose();gradient.segment<3>(nx+3*k)=l.points[k].g;}
    require((h-j.transpose()*j).norm()/h.norm()<1e-7,"right perturbation V/R Hessian differs from numerical residual Jacobian");
    require((gradient-j.transpose()*r).norm()/std::max(1.,gradient.norm())<1e-7,"V/R gradient differs from numerical Jacobian");
    auto reduced=schur(l);auto pp=h.bottomRightCorner(np,np).eval();auto cross=h.topRightCorner(nx,np).eval();
    Eigen::MatrixXd expected=h.topLeftCorner(nx,nx)-cross*pp.ldlt().solve(cross.transpose());
    Eigen::VectorXd expected_g=gradient.head(nx)-cross*pp.ldlt().solve(gradient.tail(np));
    require((reduced.H-expected).norm()<1e-6,"joint nuisance Schur Hessian");
    require((reduced.g-expected_g).norm()<1e-7,"joint nuisance Schur gradient");
}
void gauge_and_solve() {
    Options o;o.huber=1e8;o.association_radius_px=10.;o.iterations=40;
    auto truth=fixture();auto initial=perturbed(truth);
    auto result=solve(initial,o);
    require(result.converged,"metric graph must converge: "+result.reason);
    require(result.final_cost<1e-7&&result.final_cost<result.initial_cost*1e-5,"metric graph residual reduction");
    require(Pose::Logmap(truth.poses[2].between(result.graph.poses[2])).norm()<1e-4,"synthetic metric pose recovery");
    require(result.graph.poses[0].equals(truth.poses[0],1e-12),"anchor must stay fixed");
    for(const auto& s:result.steps)require(s.weak_step_norm<1e-10,"directional update must have no discarded component");
    Graph visual=fixture(false);o.use_ranges=false;auto a=schur(linearize(visual,o));
    Eigen::VectorXd gauge=Eigen::VectorXd::Zero(12);
    for(int f=1;f<3;++f)gauge.segment<3>(6*(f-1)+3)=visual.poses[f].rotation().unrotate(visual.poses[f].translation());
    require((a.H*gauge).norm()<1e-5,"monocular scale must remain unobservable");
    auto v=solve(visual,o);require(v.rank<12&&v.latest_rank<6,"scale must not receive artificial information");
    for(auto& p:visual.landmarks)p.point*=2.;for(int f=1;f<3;++f)visual.poses[f]=Pose(visual.poses[f].rotation(),2.*visual.poses[f].translation());
    require(linearize(visual,o).cost<1e-15,"monocular scale invariance");
    // Real association trust-domain backtracking: large valid descent proposals
    // must shrink to stay within a local geometric support domain.
    o.use_ranges=true;o.iterations=1;const Pose center=initial.poses[2];
    auto limited=solve(initial,o,[&](const Graph& g){return Pose::Logmap(center.between(g.poses[2])).norm()<.002;});
    require(limited.iterations==1&&limited.rejected>0&&limited.final_cost<limited.initial_cost,"invalid association trials must backtrack and recover");
    Graph empty=truth;empty.landmarks.clear();auto missing=solve(empty,o);
    require(!missing.converged&&missing.reason=="no_observations","no observations cannot be success");
    // Knowing frame 2 relative to the anchor does not make motion 1->2 known.
    ScanConstraint scan;scan.first_support={0,0,0,false};scan.second_support={2,2,0,false};
    scan.measurement=truth.poses[2];scan.sqrt_information=100.*Mat6::Identity();
    empty.scans.push_back(scan);o.use_scans=true;
    auto relative=solve(empty,o);
    require(relative.rank==6&&relative.latest_rank==0,"latest support must eliminate uncertainty of preceding pose");
}
}
int main(){try{time_and_geometry();derivatives_and_schur();gauge_and_solve();std::cout<<"core geometry, derivative, Schur, gauge and solver tests passed\n";return 0;}catch(const std::exception& e){std::cerr<<"core test: "<<e.what()<<'\n';return 1;}}
