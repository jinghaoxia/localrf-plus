#include "tracking/core.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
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
struct Spectrum {
    Eigen::VectorXd values, scaled_g, retention, filter_residual;
    Eigen::MatrixXd basis, scaled_h, visual_modes, filter_jacobian;
    int source_conflicts=0,group_rejections=0,numerical_rank=0,visual_rank=0,lidar_rank=0;
    double visual_min_retention=1.;
};
struct SupportedSource {
    Eigen::MatrixXd inverse,projector,basis;
    int rank=0;
};
SupportedSource source_support(const Eigen::MatrixXd& h,const Options& o) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> e(.5*(h+h.transpose()));
    if(e.info()!=Eigen::Success)throw std::runtime_error("source eigensolver failed");
    const double threshold=std::max(o.rank_absolute,o.rank_relative*std::max(0.,e.eigenvalues().maxCoeff()));
    SupportedSource out;out.inverse=out.projector=Eigen::MatrixXd::Zero(h.rows(),h.cols());
    out.rank=(e.eigenvalues().array()>threshold).count();out.basis.resize(h.rows(),out.rank);int column=0;
    for(int k=0;k<h.rows();++k)if(e.eigenvalues()[k]>threshold) {
        const auto u=e.eigenvectors().col(k);out.basis.col(column++)=u;
        out.inverse.noalias()+=u*u.transpose()/e.eigenvalues()[k];out.projector.noalias()+=u*u.transpose();
    }
    return out;
}
Spectrum supported(const Graph& graph,const Linearization& lin,const Reduced& reduced,const Options& o) {
    const auto d=scales(reduced.H.rows(),o);const int n=d.size();Spectrum out;
    const Eigen::MatrixXd a=reduced.visual_jacobian*d.asDiagonal();
    const Eigen::MatrixXd hv=a.transpose()*a;
    const Eigen::VectorXd gv=a.transpose()*reduced.visual_residual;
    const auto visual=source_support(hv,o);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigv(hv);
    const auto initial_step=(-visual.inverse*gv).eval();
    std::array<Eigen::MatrixXd,4> gh;
    std::array<Eigen::VectorXd,4> gg;std::array<int,4> counts{};
    for(int k=0;k<4;++k){gh[k]=Eigen::MatrixXd::Zero(n,n);gg[k]=Eigen::VectorXd::Zero(n);}
    int row=0;
    for(std::size_t k=0;k<graph.landmarks.size();++k) {
        const auto& p=graph.landmarks[k];const int count=lin.points[k].residual.size();
        const auto pixel=p.pixels.front().uv;
        const int block=(pixel.x()>=graph.calibration.K(0,2)?1:0)+(pixel.y()>=graph.calibration.K(1,2)?2:0);
        const auto j=a.middleRows(row,count);const auto r=reduced.visual_residual.segment(row,count);
        gh[block].noalias()+=j.transpose()*j;gg[block].noalias()+=j.transpose()*r;counts[block]++;row+=count;
    }
    std::vector<SupportedSource> groups;std::vector<Eigen::VectorXd> changes;
    if(o.directional&&graph.landmarks.size()>=24)for(int k=0;k<4;++k)if(counts[k]>=4) {
        auto s=source_support(hv-gh[k],o);
        changes.push_back(-s.inverse*(gv-gg[k])-initial_step);groups.push_back(std::move(s));
    }
    out.visual_modes=Eigen::MatrixXd::Zero(a.rows(),n);out.retention=Eigen::VectorXd::Ones(n);
    Eigen::MatrixXd vh=hv;Eigen::VectorXd vg=gv;
    const double cut=std::max(o.rank_absolute,o.rank_relative*std::max(0.,eigv.eigenvalues().maxCoeff()));
    for(int k=0;k<n;++k) {
        const double value=eigv.eigenvalues()[k];if(value<=1e-12)continue;
        const auto u=eigv.eigenvectors().col(k);out.visual_modes.col(k)=a*u/std::sqrt(value);
        if(!o.directional)continue;
        double variance=0.;bool stable=value>cut;
        for(std::size_t j=0;j<groups.size();++j) {
            if((u-groups[j].projector*u).squaredNorm()>.1)stable=false;
            variance+=.75*std::pow(u.dot(changes[j]),2);
        }
        out.retention[k]=stable?1./(1.+value*variance):0.;
        if(value>cut) {
            out.visual_min_retention=std::min(out.visual_min_retention,out.retention[k]);
            if(out.retention[k]<.5)++out.group_rejections;
        }
        vh.noalias()-=(1.-out.retention[k])*value*u*u.transpose();
        vg.noalias()-=(1.-out.retention[k])*u*u.dot(gv);
    }
    out.filter_jacobian=out.visual_modes.transpose()*reduced.visual_jacobian;
    out.filter_residual=out.visual_modes.transpose()*reduced.visual_residual;
    const Eigen::MatrixXd al=lin.scan_jacobian*d.asDiagonal();
    const Eigen::MatrixXd hl=al.transpose()*al;
    const Eigen::VectorXd gl=al.transpose()*lin.scan_residual;
    const auto vs=source_support(vh,o),ls=source_support(hl,o);
    out.visual_rank=vs.rank;out.lidar_rank=ls.rank;
    out.scaled_h=.5*(vh+hl+(vh+hl).transpose());out.scaled_g=vg+gl;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(out.scaled_h);out.values=eig.eigenvalues();
    auto joint=source_support(out.scaled_h,o);out.numerical_rank=joint.rank;out.basis=joint.basis;
    // Compare only the intersection of the two supported spaces. Conditional
    // curvature u'Hu alone would falsely call a coupled/null mode observed.
    if(vs.rank&&ls.rank) {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> common(2.*Eigen::MatrixXd::Identity(n,n)-vs.projector-ls.projector);
        const int count=(common.eigenvalues().array()<1e-6).count();
        if(count) {
            const Eigen::MatrixXd c=common.eigenvectors().leftCols(count);
            const Eigen::MatrixXd covariance=c.transpose()*(vs.inverse+ls.inverse)*c;
            const Eigen::VectorXd difference=c.transpose()*(-vs.inverse*vg+ls.inverse*gl);
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> modes(covariance);
            Eigen::MatrixXd projected=joint.projector;
            for(int k=0;k<count;++k) {
                const auto u=modes.eigenvectors().col(k);
                if(std::abs(u.dot(difference))<=3.*std::sqrt(std::max(1e-12,modes.eigenvalues()[k])))continue;
                ++out.source_conflicts;
                const Eigen::VectorXd bad=c*u;projected.noalias()-=bad*bad.transpose();
            }
            // Check each covariance mode: agreeing directions cannot dilute
            // one incompatible direction. Neither source is declared true.
            if(o.directional&&out.source_conflicts) {
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> stable(.5*(projected+projected.transpose()));
                const int keep=(stable.eigenvalues().array()>.5).count();
                out.basis=stable.eigenvectors().rightCols(keep);
            }
        }
    }
    return out;
}
double local_cost(const Linearization& reference,const Linearization& candidate,const Spectrum& s) {
    Eigen::VectorXd residual(s.visual_modes.rows());int first=0;
    for(std::size_t k=0;k<reference.points.size();++k) {
        const auto& weights=reference.points[k].sqrt_weights;
        if(candidate.points[k].raw_residual.size()!=weights.size())throw std::logic_error("changed visual association inside solve");
        residual.segment(first,weights.size())=weights.cwiseProduct(candidate.points[k].raw_residual);first+=weights.size();
    }
    residual.tail(reference.motion_sqrt_weights.size())=reference.motion_sqrt_weights.cwiseProduct(candidate.motion_raw_residual);
    const auto projection=(s.visual_modes.transpose()*residual).eval();
    const auto scan=reference.scan_sqrt_weights.cwiseProduct(candidate.scan_raw_residual).eval();
    return .5*(residual.squaredNorm()+scan.squaredNorm()-((1.-s.retention.array())*projection.array().square()).sum());
}
bool domain(const Graph& graph,const Options& o,const std::function<bool(const Graph&)>& extra) {
    if(o.use_ranges) for(const auto& point:graph.landmarks)
        if(point.range&&!range_domain_valid(*point.range,graph.poses,graph.calibration,o)) return false;
    if(graph.motion)for(const auto& association:graph.motion->association_guards)
        if(!range_domain_valid(association,graph.poses,graph.calibration,o))return false;
    return !extra || extra(graph);
}
void diagnostics(Result& result,const Options& o) {
    auto lin=linearize(result.graph,o);
    auto r=schur(lin);auto s=supported(result.graph,lin,r,o);
    result.final_cost=lin.cost;
    const auto physical=scales(r.H.rows(),o).cwiseInverse().eval();
    result.information=physical.asDiagonal()*s.scaled_h*physical.asDiagonal();
    result.gradient=physical.asDiagonal()*s.scaled_g;
    result.visual_rank=s.visual_rank;result.lidar_rank=s.lidar_rank;result.visual_min_retention=s.visual_min_retention;
    result.eigenvalues=s.values;result.strong_basis=s.basis;
    result.dimension=r.H.rows();result.rank=s.basis.cols();
    result.source_conflicts=s.source_conflicts;result.group_rejections=s.group_rejections;
    result.numerical_rank=s.numerical_rank;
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
    auto& points=result.graph.landmarks;
    points.erase(std::remove_if(points.begin(),points.end(),[&](Landmark& point) {
        bool valid=point.point.allFinite()&&point.pixels.size()>=2;
        for(const auto& obs:point.pixels) {
            const auto pc=result.graph.poses.at(obs.frame).compose(result.graph.calibration.body_camera).transformTo(point.point);
            valid=valid&&pc.allFinite()&&pc.z()>.1&&obs.uv.allFinite();
        }
        if(!valid){++result.removed_landmarks;return true;}
        if(o.use_ranges&&point.range&&!range_domain_valid(*point.range,result.graph.poses,result.graph.calibration,o)) {
            point.range.reset();++result.removed_ranges;
        }
        return false;
    }),points.end());
    if(result.graph.landmarks.empty()&&result.graph.scans.empty()&&(!result.graph.motion||!result.graph.motion->sqrt_information.rows())) {result.reason="no_observations";return result;}
    if(!domain(result.graph,o,extra)) {result.reason="initial_outside_association_domain";return result;}
    double lambda=1e-3;
    try {
        result.initial_cost=result.final_cost=linearize(result.graph,o,true,true,false).cost;
        for(int iteration=0;iteration<o.iterations;++iteration) {
            auto lin=linearize(result.graph,o);auto reduced=schur(lin);auto spec=supported(result.graph,lin,reduced,o);
            auto d=scales(reduced.H.rows(),o);Eigen::VectorXd g=spec.scaled_g;
            Eigen::MatrixXd basis=spec.basis;
            if(!o.directional) basis=Eigen::MatrixXd::Identity(g.size(),g.size());
            StepRecord record;record.iteration=iteration;record.rank=spec.basis.cols();
            record.source_conflicts=spec.source_conflicts;record.group_rejections=spec.group_rejections;
            record.numerical_rank=spec.numerical_rank;
            record.visual_rank=spec.visual_rank;record.lidar_rank=spec.lidar_rank;record.visual_min_retention=spec.visual_min_retention;
            record.cost_before=record.cost_after=local_cost(lin,lin,spec);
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
                const Eigen::VectorXd removed=spec.filter_jacobian*dx;
                gd-=((1.-spec.retention.array())*removed.array()*spec.filter_residual.array()).sum();
                qd-=((1.-spec.retention.array())*removed.array().square()).sum();
                for(int backtrack=0;backtrack<10&&!record.accepted;++backtrack) {
                    const double alpha=std::ldexp(1.,-backtrack);
                    Graph candidate=result.graph;
                    for(int frame=result.graph.begin+1;frame<result.graph.end;++frame)
                        candidate.poses[frame]=result.graph.poses[frame].compose(Pose::Expmap(alpha*dx.segment<6>(6*(frame-result.graph.begin-1))));
                    for(std::size_t j=0;j<dp.size();++j) candidate.landmarks[j].point+=alpha*dp[j];
                    try {
                        if(!domain(candidate,o,extra)) {++record.association_rejections;throw std::domain_error("association trial rejected");}
                        const auto trial_model=linearize(candidate,o,true,true,false);
                        const double cost=local_cost(lin,trial_model,spec);
                        const double predicted=-alpha*gd-.5*alpha*alpha*qd;
                        if(std::isfinite(cost)&&cost<record.cost_before&&predicted>0.&&
                           (record.cost_before-cost)/predicted>1e-4) {
                            result.graph=std::move(candidate);record.accepted=true;record.cost_after=cost;
                            record.step_norm=alpha*dq.norm();
                            record.weak_step_norm=(alpha*(dq-spec.basis*(spec.basis.transpose()*dq))).norm();
                            record.damping=lambda;lambda=std::max(1e-9,lambda*.3);
                            ++result.iterations;result.final_cost=trial_model.cost;
                        } else {++record.rejected;}
                    } catch(const std::domain_error&) {++record.rejected;}
                }
                if(!record.accepted) lambda*=10.;
            }
            result.rejected+=record.rejected;result.association_rejections+=record.association_rejections;
            result.steps.push_back(record);if(progress) progress(record);
            if(!record.accepted) {result.reason="no_valid_descent_step";break;}
            const double improvement=record.cost_before-record.cost_after;
            if(improvement<=1e-10+1e-7*std::max(1.,record.cost_before)) {
                // A tiny accepted step may be imposed by association boundaries.
                // It is not convergence unless the remaining supported gradient is small.
                const auto check=linearize(result.graph,o);const auto rr=schur(check);
                const auto ss=supported(result.graph,check,rr,o);
                Eigen::MatrixXd bb=ss.basis;if(!o.directional)bb=Eigen::MatrixXd::Identity(rr.g.size(),rr.g.size());
                double pg=bb.cols()?(bb.transpose()*ss.scaled_g).lpNorm<Eigen::Infinity>():0.;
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
