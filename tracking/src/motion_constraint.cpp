#include "tracking/core.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <limits>
#include <stdexcept>

namespace tracking {
Eigen::VectorXd motion_coordinates(const MotionConstraint& factor,const std::vector<Pose>& poses) {
    const int count=factor.end-factor.begin-1;
    if(count<1||factor.reference.size()!=static_cast<std::size_t>(count+1)||factor.end>static_cast<int>(poses.size()))
        throw std::invalid_argument("invalid visual motion window");
    Eigen::VectorXd q(6*count);
    for(int j=0;j<count;++j) {
        const int frame=factor.begin+j+1;
        q.segment<3>(6*j)=gtsam::Rot3::Logmap(factor.reference[j+1].rotation().between(poses[frame].rotation()))/factor.rotation_scale;
        const auto measured=factor.reference[j].between(factor.reference[j+1]).translation();
        q.segment<3>(6*j+3)=(poses[frame-1].between(poses[frame]).translation()-measured)/factor.translation_scale;
    }
    return q;
}
MotionConstraint condense_visual_motion(const Result& visual,const Options& o,const std::string& components) {
    if(components!="full"&&components!="translation"&&components!="xy")throw std::invalid_argument("invalid motion components");
    const auto& graph=visual.graph;const int n=6*(graph.end-graph.begin-1);
    MotionConstraint factor;factor.begin=graph.begin;factor.end=graph.end;factor.components=components;
    factor.rotation_scale=o.rotation_scale;factor.translation_scale=o.translation_scale;
    for(int i=graph.begin;i<graph.end;++i)factor.reference.push_back(graph.poses.at(i));
    factor.sqrt_information=Eigen::MatrixXd::Zero(0,n);factor.offset.resize(0);
    if(visual.information.rows()!=n||visual.gradient.size()!=n)return factor;
    // q = [right rotation, adjacent translation expressed in the previous body].
    // This change of variables keeps cross-frame and rotation/translation coupling.
    Eigen::MatrixXd chart=Eigen::MatrixXd::Zero(n,n);
    for(int j=0;j<n/6;++j) {
        const auto& previous=factor.reference[j];const auto& current=factor.reference[j+1];
        const Pose relative=previous.between(current);
        chart.block<3,3>(6*j,6*j)=Eigen::Matrix3d::Identity()/o.rotation_scale;
        chart.block<3,3>(6*j+3,6*j+3)=relative.rotation().matrix()/o.translation_scale;
        if(j) {
            chart.block<3,3>(6*j+3,6*(j-1))=skew(relative.translation())/o.translation_scale;
            chart.block<3,3>(6*j+3,6*(j-1)+3)=-Eigen::Matrix3d::Identity()/o.translation_scale;
        }
    }
    const Eigen::MatrixXd inverse=chart.fullPivLu().inverse();
    const Eigen::MatrixXd h=inverse.transpose()*visual.information*inverse;
    const Eigen::VectorXd g=inverse.transpose()*visual.gradient;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(.5*(h+h.transpose()));
    if(eig.info()!=Eigen::Success)throw std::runtime_error("visual motion eigensolver failed");
    const double numerical=std::max(1e-12,1e-10*std::max(0.,eig.eigenvalues().maxCoeff()));
    const int rank=(eig.eigenvalues().array()>numerical).count();
    Eigen::MatrixXd a(rank,n);Eigen::VectorXd b(rank);int row=0;
    for(int k=0;k<n;++k)if(eig.eigenvalues()[k]>numerical) {
        a.row(row)=std::sqrt(eig.eigenvalues()[k])*eig.eigenvectors().col(k).transpose();
        b[row++]=eig.eigenvectors().col(k).dot(g)/std::sqrt(eig.eigenvalues()[k]);
    }
    std::vector<int> kept,eliminated;
    for(int k=0;k<n;++k) {
        const bool keep=components=="full"||(k%6>=3&&(components!="xy"||k%6<5));
        (keep?kept:eliminated).push_back(k);
    }
    Eigen::MatrixXd selected(rank,kept.size()),nuisance(rank,eliminated.size());
    for(std::size_t k=0;k<kept.size();++k)selected.col(k)=a.col(kept[k]);
    for(std::size_t k=0;k<eliminated.size();++k)nuisance.col(k)=a.col(eliminated[k]);
    if(rank&&nuisance.cols()) {
        // Marginalize uncertain rotations (and Z for XY), never condition on
        // them as known. Column normalization preserves weak nuisance directions.
        for(int k=0;k<nuisance.cols();++k)if(nuisance.col(k).norm()>0.)nuisance.col(k)/=nuisance.col(k).norm();
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(nuisance,Eigen::ComputeThinU|Eigen::ComputeThinV);
        const double cut=std::numeric_limits<double>::epsilon()*std::max(nuisance.rows(),nuisance.cols())*svd.singularValues()[0];
        const int nuisance_rank=(svd.singularValues().array()>cut).count();
        const auto u=svd.matrixU().leftCols(nuisance_rank);
        selected=(selected-u*(u.transpose()*selected)).eval();b=(b-u*(u.transpose()*b)).eval();
    }
    const Eigen::MatrixXd reduced=selected.transpose()*selected;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> final(reduced);
    const double cut=std::max(o.rank_absolute,o.rank_relative*std::max(0.,final.eigenvalues().maxCoeff()));
    const int kept_rank=(final.eigenvalues().array()>cut).count();
    factor.sqrt_information=Eigen::MatrixXd::Zero(kept_rank,n);factor.offset.resize(kept_rank);row=0;
    for(int k=0;k<reduced.rows();++k)if(final.eigenvalues()[k]>cut) {
        const auto u=final.eigenvectors().col(k);const double sigma=std::sqrt(final.eigenvalues()[k]);
        for(std::size_t j=0;j<kept.size();++j)factor.sqrt_information(row,kept[j])=sigma*u[j];
        factor.offset[row++]=u.dot(selected.transpose()*b)/sigma;
    }
    // A discarded visual factor must not constrain an otherwise usable ICP.
    if(kept_rank&&o.use_ranges)for(const auto& landmark:graph.landmarks)
        if(landmark.range)factor.association_guards.push_back(*landmark.range);
    return factor;
}
} // namespace tracking
