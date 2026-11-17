#include "tracking/core.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tracking {
namespace {
Eigen::VectorXd scales(int n, const Options& o) {
    Eigen::VectorXd d(n);
    for (int i=0;i<n;++i) d[i] = i%6 < 3 ? o.rotation_scale : o.translation_scale;
    return d;
}
Eigen::MatrixXd inverse_positive(const Eigen::MatrixXd& h) {
    if (!h.rows()) return h;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> e(.5*(h+h.transpose()));
    if (e.info()!=Eigen::Success) throw std::runtime_error("information eigensolver failed");
    auto inv=Eigen::VectorXd::Zero(h.rows()).eval();
    const double cutoff=std::max(1e-12, e.eigenvalues().maxCoeff()*1e-10);
    for(int k=0;k<h.rows();++k) if(e.eigenvalues()[k]>cutoff) inv[k]=1./e.eigenvalues()[k];
    return e.eigenvectors()*inv.asDiagonal()*e.eigenvectors().transpose();
}
struct Spectrum { Eigen::VectorXd values; Eigen::MatrixXd basis, scaled_h; };
Spectrum supported(const Graph& graph, const Reduced& reduced, const Options& o) {
    const auto d=scales(reduced.H.rows(),o);
    Spectrum output;
    output.scaled_h=d.asDiagonal()*reduced.H*d.asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(output.scaled_h);
    if(eig.info()!=Eigen::Success || !eig.eigenvalues().allFinite()) throw std::runtime_error("pose eigensolver failed");
    output.values=eig.eigenvalues();
    double threshold=std::max(o.rank_absolute, o.rank_relative*std::max(0.,output.values.maxCoeff()));
    std::vector<Reduced> groups;
    // Independent track groups preserve each track's joint pixel/range nuisance.
    // Their common calibration/time biases are deliberately NOT called independent noise.
    if(graph.landmarks.size()>=24) for(int held=0;held<4;++held) {
        Graph sub=graph; sub.landmarks.clear();
        for(const auto& p:graph.landmarks) if(p.id%4!=static_cast<std::size_t>(held)) sub.landmarks.push_back(p);
        auto r=schur(linearize(sub,o));
        r.H=d.asDiagonal()*r.H*d.asDiagonal(); r.g=d.asDiagonal()*r.g;
        groups.push_back(std::move(r));
    }
    std::optional<Reduced> visual, lidar;
    if(o.use_scans && !graph.scans.empty()) {
        visual=schur(linearize(graph,o,true,false));
        Graph only=graph; only.landmarks.clear(); lidar=schur(linearize(only,o));
        for(auto* r:{&*visual,&*lidar}) { r->H=d.asDiagonal()*r->H*d.asDiagonal();r->g=d.asDiagonal()*r->g; }
    }
    std::vector<int> keep;
    for(int k=0;k<output.values.size();++k) {
        const auto u=eig.eigenvectors().col(k); double value=output.values[k];
        if(value<=threshold) continue;
        bool stable=true; bool positive=false,negative=false;
        for(const auto& r:groups) {
            const double h=u.dot(r.H*u), g=u.dot(r.g);
            if(h < std::max(.2*value,.5*threshold)) stable=false;
            if(h>threshold) {positive|=g>3.*std::sqrt(h);negative|=g<-3.*std::sqrt(h);}
        }
        if(positive&&negative) stable=false;
        if(visual&&lidar) {
            const double hv=u.dot(visual->H*u), hl=u.dot(lidar->H*u);
            if(hv>threshold&&hl>threshold) {
                const double a=-u.dot(visual->g)/hv,b=-u.dot(lidar->g)/hl;
                if(a*b<0. && std::abs(a-b)>3.*std::sqrt(1./hv+1./hl)) stable=false;
            }
        }
        if(stable) keep.push_back(k);
    }
    output.basis.resize(reduced.H.rows(),keep.size());
    for(std::size_t k=0;k<keep.size();++k) output.basis.col(k)=eig.eigenvectors().col(keep[k]);
    return output;
}
bool domain(const Graph& graph,const Options& o,const std::function<bool(const Graph&)>& extra) {
    if(o.use_ranges) for(const auto& point:graph.landmarks)
        if(point.range&&!range_domain_valid(*point.range,graph.poses,graph.calibration,o)) return false;
    return !extra || extra(graph);
}
void diagnostics(Result& result,const Options& o) {
    auto lin=linearize(result.graph,o);
    auto r=schur(lin);auto s=supported(result.graph,r,o);
    result.final_cost=lin.cost;result.information=r.H;
    result.eigenvalues=s.values;result.strong_basis=s.basis;
    result.dimension=r.H.rows();result.rank=s.basis.cols();
    // Express the last variable as the RIGHT increment of X_prev^-1 X_last.
    // dx_last = dx_relative + Ad(Z^-1) dx_prev; then eliminate earlier poses.
    const Eigen::MatrixXd supported_h=s.basis*(s.basis.transpose()*s.scaled_h*s.basis)*s.basis.transpose();
    Eigen::MatrixXd transform=Eigen::MatrixXd::Identity(supported_h.rows(),supported_h.cols());
    if(supported_h.rows()>6) {
        const Pose relative=result.graph.poses[result.graph.end-2].between(result.graph.poses[result.graph.end-1]);
        const auto d=scales(6,o);
        transform.block(supported_h.rows()-6,supported_h.cols()-12,6,6)=
            d.cwiseInverse().asDiagonal()*relative.inverse().AdjointMap()*d.asDiagonal();
    }
    const Eigen::MatrixXd h=transform.transpose()*supported_h*transform;
    const int other=h.rows()-6;
    Eigen::MatrixXd latest=h.bottomRightCorner(6,6);
    if(other>0) latest-=h.bottomLeftCorner(6,other)*inverse_positive(h.topLeftCorner(other,other))*h.topRightCorner(other,6);
    Eigen::SelfAdjointEigenSolver<Mat6> eigen(.5*(latest+latest.transpose()));
    result.latest_eigenvalues=eigen.eigenvalues();
    double threshold=std::max(o.rank_absolute,o.rank_relative*std::max(0.,result.latest_eigenvalues.maxCoeff()));
    result.latest_rank=(result.latest_eigenvalues.array()>threshold).count();
    double pixels=0.,ranges=0.;std::size_t np=0,nr=0;
    for(const auto& point:result.graph.landmarks) {
        for(const auto& p:point.pixels) {
            auto camera=result.graph.poses[p.frame].compose(result.graph.calibration.body_camera);
            pixels+=(project(camera.transformTo(point.point),result.graph.calibration.K)-p.uv).squaredNorm();++np;
        }
        if(o.use_ranges&&point.range) {
            const auto& obs=*point.range;
            auto lidar=timed_pose(result.graph.poses,obs.support).compose(result.graph.calibration.body_lidar);
            double e=lidar.transformTo(point.point).norm()-obs.range;ranges+=e*e;++nr;
        }
    }
    result.pixel_rmse=np?std::sqrt(pixels/np):0.;result.range_rmse=nr?std::sqrt(ranges/nr):0.;
}
}
Result solve(Graph graph,const Options& o,const std::function<bool(const Graph&)>& extra,
             const std::function<void(const StepRecord&)>& progress) {
    if(o.iterations<1||o.rotation_scale<=0||o.translation_scale<=0||o.pixel_sigma<=0||
       o.uniform_step_scale<=0||o.uniform_step_scale>1||o.huber<=0||o.rank_absolute<0||o.rank_relative<0)
        throw std::invalid_argument("invalid solver options");
    Result result;result.graph=std::move(graph);
    if(result.graph.landmarks.empty()&&result.graph.scans.empty()) {result.reason="no_observations";return result;}
    if(!domain(result.graph,o,extra)) {result.reason="initial_outside_association_domain";return result;}
    double lambda=1e-3;
    try {
        result.initial_cost=result.final_cost=linearize(result.graph,o,true,true,false).cost;
        for(int iteration=0;iteration<o.iterations;++iteration) {
            auto lin=linearize(result.graph,o);auto reduced=schur(lin);auto spec=supported(result.graph,reduced,o);
            auto d=scales(reduced.H.rows(),o);Eigen::VectorXd g=d.asDiagonal()*reduced.g;
            Eigen::MatrixXd basis=spec.basis;
            if(!o.directional) basis=Eigen::MatrixXd::Identity(g.size(),g.size());
            StepRecord record;record.iteration=iteration;record.rank=spec.basis.cols();
            record.cost_before=record.cost_after=lin.cost;
            const double pose_gradient=basis.cols()?(basis.transpose()*g).lpNorm<Eigen::Infinity>():0.;
            double point_gradient=0.;for(const auto& p:lin.points) point_gradient=std::max(point_gradient,p.g.norm());
            if(pose_gradient<1e-6&&point_gradient<1e-6) {
                result.converged=spec.basis.cols()>0;
                result.reason=result.converged?"supported_gradient_tolerance":"no_supported_motion";break;
            }
            for(int trial=0;trial<10&&!record.accepted;++trial) {
                Eigen::MatrixXd hb=basis.transpose()*spec.scaled_h*basis;
                hb.diagonal().array()+=lambda;
                Eigen::VectorXd dq=Eigen::VectorXd::Zero(g.size());
                if(basis.cols()) dq=-basis*hb.ldlt().solve(basis.transpose()*g);
                // A common trust region, not an axis-specific motion prior.
                if(dq.norm()>5.) dq*=5./dq.norm();
                double scale=o.uniform_step_scale;
                if(iteration<static_cast<int>(o.reference_step_norms.size())&&dq.norm()>0.)
                    scale=std::min(scale,o.reference_step_norms[iteration]/dq.norm());
                dq*=scale;
                Eigen::VectorXd dx=d.asDiagonal()*dq;
                std::vector<Eigen::Vector3d> dp;
                for(std::size_t j=0;j<lin.points.size();++j)
                    dp.push_back(reduced.point_step_constant[j]+reduced.point_step_pose[j]*dx);
                double gd=lin.g.dot(dx), qd=dx.dot(lin.H*dx);
                for(std::size_t j=0;j<dp.size();++j)
                { gd+=lin.points[j].g.dot(dp[j]);
                  qd+=dp[j].dot(lin.points[j].H*dp[j])+2.*dx.dot(lin.points[j].cross*dp[j]); }
                for(int backtrack=0;backtrack<10&&!record.accepted;++backtrack) {
                    const double alpha=std::ldexp(1.,-backtrack);
                    Graph candidate=result.graph;
                    for(int frame=result.graph.begin+1;frame<result.graph.end;++frame)
                        candidate.poses[frame]=result.graph.poses[frame].compose(Pose::Expmap(alpha*dx.segment<6>(6*(frame-result.graph.begin-1))));
                    for(std::size_t j=0;j<dp.size();++j) candidate.landmarks[j].point+=alpha*dp[j];
                    try {
                        if(!domain(candidate,o,extra)) throw std::domain_error("association trial rejected");
                        const double cost=linearize(candidate,o,true,true,false).cost;
                        const double predicted=-alpha*gd-.5*alpha*alpha*qd;
                        if(std::isfinite(cost)&&cost<lin.cost&&predicted>0.&&
                           (lin.cost-cost)/predicted>1e-4) {
                            result.graph=std::move(candidate);record.accepted=true;record.cost_after=cost;
                            record.step_norm=alpha*dq.norm();
                            record.weak_step_norm=(alpha*(dq-spec.basis*(spec.basis.transpose()*dq))).norm();
                            record.damping=lambda;lambda=std::max(1e-9,lambda*.3);
                            ++result.iterations;result.final_cost=cost;
                        } else {++record.rejected;}
                    } catch(const std::domain_error&) {++record.rejected;}
                }
                if(!record.accepted) lambda*=10.;
            }
            result.rejected+=record.rejected;result.steps.push_back(record);if(progress) progress(record);
            if(!record.accepted) {result.reason="no_valid_descent_step";break;}
            const double improvement=record.cost_before-record.cost_after;
            if(improvement<=1e-10+1e-7*std::max(1.,record.cost_before)) {
                // A tiny accepted step may be imposed by association boundaries.
                // It is not convergence unless the remaining supported gradient is small.
                const auto check=linearize(result.graph,o);const auto rr=schur(check);
                const auto ss=supported(result.graph,rr,o);
                Eigen::MatrixXd bb=ss.basis;if(!o.directional)bb=Eigen::MatrixXd::Identity(rr.g.size(),rr.g.size());
                double pg=bb.cols()?(bb.transpose()*d.asDiagonal()*rr.g).lpNorm<Eigen::Infinity>():0.;
                double point_pg=0.;for(const auto& p:check.points)point_pg=std::max(point_pg,p.g.norm());
                result.converged=ss.basis.cols()>0&&pg<1e-6&&point_pg<1e-6;
                result.reason=result.converged?"supported_gradient_tolerance":"cost_stagnation";break;
            }
        }
        if(result.reason.empty()) result.reason="iteration_limit";
        diagnostics(result,o);
    } catch(const std::exception& error) { result.reason=std::string("solver_error: ")+error.what(); }
    return result;
}
} // namespace tracking
