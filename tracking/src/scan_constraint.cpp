#include "tracking/core.hpp"
#include <Eigen/Eigenvalues>
#include <opencv2/flann.hpp>
#include <opencv2/flann/kdtree_single_index.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace tracking {
namespace {
using Cloud = std::vector<RawPoint>;
using Cell = std::tuple<long long,long long,long long>;
constexpr int minimum_pairs=40;
constexpr double match_distance=.6;
Vec6 scales(const Options& o) {
    Vec6 d;d.head<3>().setConstant(o.rotation_scale);d.tail<3>().setConstant(o.translation_scale);return d;
}
Cell cell(const Eigen::Vector3d& p,double size) {
    return {static_cast<long long>(std::floor(p.x()/size)),static_cast<long long>(std::floor(p.y()/size)),
            static_cast<long long>(std::floor(p.z()/size))};
}
unsigned group(const Cell& c) {
    const auto mix=[](std::uint64_t x) {x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);};
    return (mix(std::get<0>(c))^mix(std::get<1>(c)+173)^mix(std::get<2>(c)+371))%4;
}
Cloud select(const Cloud& input,std::size_t residue,const Options& options,const Pose& body_lidar) {
    std::map<Cell,RawPoint> voxels;std::set<std::size_t> ids;
    for(const auto& p:input) {
        if(p.id%4!=residue||!p.xyz.allFinite())continue;
        if(!ids.insert(p.id).second)throw std::invalid_argument("duplicate scan raw ID");
        if(p.xyz.norm()<.5||p.xyz.norm()>30.)continue;
        if(options.scan_front_filter) {
            const auto body=body_lidar.transformFrom(p.xyz);
            if(body.x()>2.&&body.x()<12.&&std::abs(body.y())<1.3&&body.z()>.35)continue;
        }
        const auto c=cell(p.xyz,.12);auto found=voxels.find(c);
        if(found==voxels.end()||p.id<found->second.id)voxels[c]=p;
    }
    Cloud output;for(const auto& item:voxels)output.push_back(item.second);return output;
}
class Index {
    std::vector<double> storage;
    cvflann::Matrix<double> points;
    mutable cvflann::KDTreeSingleIndex<cvflann::L2<double>> tree;
    static std::vector<double> coordinates(const Cloud& c) {
        std::vector<double> a;for(const auto& p:c)for(int k=0;k<3;++k)a.push_back(p.xyz[k]);return a;
    }
public:
    explicit Index(const Cloud& c):storage(coordinates(c)),points(storage.data(),c.size(),3),
        tree(points,cvflann::KDTreeSingleIndexParams(12)){tree.buildIndex();}
    std::vector<std::pair<int,double>> nearest(const Eigen::Vector3d& p,int count=1) const {
        std::vector<int> ids(count);std::vector<double> ds(count);double xyz[3]{p.x(),p.y(),p.z()};
        cvflann::Matrix<double> query(xyz,1,3),distances(ds.data(),1,count);
        cvflann::Matrix<int> indices(ids.data(),1,count);
        tree.knnSearch(query,indices,distances,count,cvflann::SearchParams(-1,0.,true));
        std::vector<std::pair<int,double>> out;for(int i=0;i<count;++i)out.emplace_back(ids[i],ds[i]);return out;
    }
};
struct Normal {Eigen::Vector3d center=Eigen::Vector3d::Zero(),normal=Eigen::Vector3d::Zero();bool valid=false;};
// Temporary local tangent estimates, never shared surface variables. Increase
// neighbourhood size until two genuinely 2-D supports agree; a scan line alone
// cannot define a normal. No world-up or roll/pitch axis is assumed.
std::vector<Normal> normals(const Cloud& cloud,const Index& index) {
    std::vector<Normal> out(cloud.size());
    for(std::size_t i=0;i<cloud.size();++i) {
        const auto near=index.nearest(cloud[i].xyz,std::min<int>(128,cloud.size()));
        Normal previous;
        for(int k:{12,24,48,96,128}) {
            if(k>static_cast<int>(near.size())||near[k-1].second>1.8*1.8)break;
            Eigen::Vector3d center=Eigen::Vector3d::Zero();
            for(int j=0;j<k;++j)center+=cloud[near[j].first].xyz;center/=k;
            Eigen::Matrix3d cov=Eigen::Matrix3d::Zero();
            for(int j=0;j<k;++j){const auto d=(cloud[near[j].first].xyz-center).eval();cov.noalias()+=d*d.transpose()/k;}
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
            if(eig.info()!=Eigen::Success)continue;
            const auto e=eig.eigenvalues();
            if(e[1]<.003||e[1]<.03*e[2]||e[0]>.08*e[1])continue;
            Normal current{center,eig.eigenvectors().col(0),true};
            if(previous.valid&&std::abs(previous.normal.dot(current.normal))>.985&&
               std::abs(previous.normal.dot(current.center-previous.center))<.03) {
                out[i]=current;break;
            }
            previous=current;
        }
    }
    return out;
}
struct Surface {
    Cloud points;Index index;std::vector<Normal> tangent;
    explicit Surface(Cloud c):points(std::move(c)),index(points),tangent(normals(points,index)){}
};
struct Associations {
    std::vector<IcpCorrespondence> rows;
    double first_support=0.,second_support=0.;bool valid=false;
};
struct SpatialGroups {
    Pose initial,body_lidar;
    Eigen::Vector2d split=Eigen::Vector2d::Zero();
    Eigen::Vector3d position(const IcpCorrespondence& row) const {
        // Both directions are expressed in the FIRST scan's reference body.
        // The fixed initial transform keeps a probe from changing its groups.
        return body_lidar.transformFrom(row.reverse?row.point:initial.transformFrom(row.point));
    }
    SpatialGroups(const std::vector<IcpCorrespondence>& rows,const Pose& pose,const Pose& extrinsic)
        :initial(pose),body_lidar(extrinsic) {
        std::array<std::vector<double>,2> coordinates;
        for(const auto& row:rows) {
            const auto p=position(row);
            for(int axis=0;axis<2;++axis)coordinates[axis].push_back(p[axis]);
        }
        for(int axis=0;axis<2;++axis)if(!coordinates[axis].empty()) {
            auto& values=coordinates[axis];std::sort(values.begin(),values.end());
            const std::size_t middle=values.size()/2;
            split[axis]=values.size()%2?values[middle]:.5*(values[middle-1]+values[middle]);
        }
    }
    void assign(std::vector<IcpCorrespondence>& rows) const {
        for(auto& row:rows) {
            const auto p=position(row);
            row.group=(p.x()>=split.x()?1u:0u)+(p.y()>=split.y()?2u:0u);
        }
    }
};
Associations associate(const Surface& first,const Surface& second,const Pose& pose,const Options& o) {
    Associations out;std::map<Cell,int> counts;std::vector<Cell> blocks;
    const auto inverse=pose.inverse();const double sigma=std::max(.03,o.range_floor);
    int supported_a=0,supported_b=0;
    for(int direction=0;direction<2;++direction) {
        const auto& query=direction?first:second;const auto& reference=direction?second:first;
        for(const auto& p:query.points) {
            const auto transformed=direction?inverse.transformFrom(p.xyz):pose.transformFrom(p.xyz);
            const auto closest=reference.index.nearest(transformed)[0];
            if(closest.second>match_distance*match_distance)continue;
            (direction?supported_a:supported_b)++;
            const auto& tangent=reference.tangent[closest.first];if(!tangent.valid)continue;
            const double r=tangent.normal.dot(transformed-tangent.center)/sigma;
            if(std::abs(r)>6.)continue;
            const auto block=cell(direction?p.xyz:transformed,.75);
            const double robust=std::min(1.,o.huber/std::max(1e-12,std::abs(r)));
            out.rows.push_back({p.xyz,tangent.center,tangent.normal,std::sqrt(robust)/sigma,bool(direction),group(block)});
            blocks.push_back(block);++counts[block];
        }
    }
    out.first_support=double(supported_a)/first.points.size();out.second_support=double(supported_b)/second.points.size();
    for(std::size_t k=0;k<out.rows.size();++k)out.rows[k].sqrt_weight*=std::sqrt(std::min(1.,4./counts[blocks[k]]));
    out.valid=out.rows.size()>=minimum_pairs&&counts.size()>=4&&out.first_support>=.35&&out.second_support>=.35;
    return out;
}
std::pair<Eigen::VectorXd,Eigen::MatrixXd> raw_residual(const std::vector<IcpCorrespondence>& rows,const Pose& pose,bool derivatives) {
    Eigen::VectorXd r(rows.size());Eigen::MatrixXd j=Eigen::MatrixXd::Zero(rows.size(),6);
    const auto R=pose.rotation().matrix();const auto inverse=pose.inverse();
    for(std::size_t k=0;k<rows.size();++k) {
        const auto& p=rows[k];const auto transformed=p.reverse?inverse.transformFrom(p.point):pose.transformFrom(p.point);
        r[k]=p.sqrt_weight*p.normal.dot(transformed-p.center);
        if(derivatives) {
            Eigen::Matrix<double,3,6> derivative;
            if(p.reverse){derivative.leftCols<3>()=skew(transformed);derivative.rightCols<3>()=-Eigen::Matrix3d::Identity();}
            else{derivative.leftCols<3>()=-R*skew(p.point);derivative.rightCols<3>()=R;}
            j.row(k)=p.sqrt_weight*p.normal.transpose()*derivative;
        }
    }
    return {r,j};
}
Mat6 inverse_information(const Mat6& h,const Options& o) {
    Eigen::SelfAdjointEigenSolver<Mat6> e(h);Mat6 inverse=Mat6::Zero();
    const double threshold=std::max(o.rank_absolute,.001*std::max(0.,e.eigenvalues().maxCoeff()));
    for(int k=0;k<6;++k)if(e.eigenvalues()[k]>threshold)
        inverse.noalias()+=e.eigenvectors().col(k)*e.eigenvectors().col(k).transpose()/e.eigenvalues()[k];
    return inverse;
}
} // namespace

std::pair<Eigen::VectorXd,Eigen::MatrixXd> icp_residual(const ScanConstraint& factor,const Pose& relative,bool derivatives) {
    if(factor.projection.cols()!=static_cast<int>(factor.correspondences.size()))throw std::invalid_argument("ICP projection/correspondence mismatch");
    const auto raw=raw_residual(factor.correspondences,relative,derivatives);
    return {factor.projection*raw.first,factor.projection*raw.second};
}

ScanConstraint associate_scan(const Cloud& first,const Cloud& second,const Pose& initial,const Options& o,const Pose& body_lidar) {
    if(o.rotation_scale<=0||o.translation_scale<=0||o.range_floor<=0||o.scan_variance_floor<0||!std::isfinite(o.scan_variance_floor))throw std::invalid_argument("invalid scan uncertainty scales");
    ScanConstraint out;out.reference_pose=initial;out.reason="insufficient_scan_support";out.projection.resize(0,0);
    auto a=select(first,3,o,body_lidar),b=select(second,1,o,body_lidar);out.first_points=a.size();out.second_points=b.size();
    for(const auto& p:a)out.first_ids.push_back(p.id);
    for(const auto& p:b)out.second_ids.push_back(p.id);
    if(a.size()<minimum_pairs||b.size()<minimum_pairs)return out;
    const Surface target(std::move(a)),source(std::move(b));auto associations=associate(target,source,initial,o);
    std::optional<SpatialGroups> spatial_groups;
    if(o.scan_spatial_groups) {
        spatial_groups.emplace(associations.rows,initial,body_lidar);
        spatial_groups->assign(associations.rows);
    }
    out.initial_support_first=associations.first_support;out.initial_support_second=associations.second_support;
    out.correspondences=associations.rows;out.pairs=associations.rows.size();out.projection.resize(0,out.pairs);
    const auto raw=raw_residual(out.correspondences,initial,true);const Vec6 d=scales(o);
    const Eigen::MatrixXd j=raw.second*d.asDiagonal();const Mat6 h=j.transpose()*j;const Vec6 g=j.transpose()*raw.first;
    std::array<Mat6,4> block_h;std::array<Vec6,4> block_g;
    for(int k=0;k<4;++k){block_h[k]=Mat6::Zero();block_g[k]=Vec6::Zero();}
    for(std::size_t k=0;k<out.pairs;++k) {
        const int block=out.correspondences[k].group;const Vec6 row=j.row(k).transpose();
        block_h[block].noalias()+=row*row.transpose();block_g[block].noalias()+=row*raw.first[k];
        out.group_weights[block]+=std::pow(out.correspondences[k].sqrt_weight,2);
    }
    for(int block=0;block<4;++block) {
        Eigen::SelfAdjointEigenSolver<Mat6> e(block_h[block]);
        const double threshold=std::max(o.rank_absolute,.001*std::max(0.,e.eigenvalues().maxCoeff()));
        out.group_ranks[block]=(e.eigenvalues().array()>threshold).count();
    }
    if(!associations.valid){out.reason="insufficient_valid_icp_normals_or_overlap";return out;}
    Eigen::SelfAdjointEigenSolver<Mat6> eig(h);out.eigenvalues=eig.eigenvalues();
    const double threshold=std::max(o.rank_absolute,.001*std::max(0.,eig.eigenvalues().maxCoeff()));
    out.geometric_rank=(eig.eigenvalues().array()>threshold).count();const Vec6 full_step=-inverse_information(h,o)*g;
    std::vector<Eigen::RowVectorXd> projection;
    for(int k=0;k<6;++k) {
        const double value=eig.eigenvalues()[k];if(value<=threshold)continue;
        const Vec6 u=eig.eigenvectors().col(k);double variance=0.,maximum=0.;bool stable=true;
        for(int group=0;group<4;++group) {
            const Mat6 sub=h-block_h[group];const Mat6 inverse=inverse_information(sub,o);
            if((u-inverse*sub*u).squaredNorm()>.1||u.dot(sub*u)<.2*value)stable=false;
            const double change=u.dot(-inverse*(g-block_g[group])-full_step);
            variance+=.75*change*change;maximum=std::max(maximum,std::abs(change));
        }
        out.block_consistency=std::max(out.block_consistency,maximum);
        // Reassociate at nearby hypotheses, then evaluate their evidence back
        // at the SAME current pose. There is no independent ICP pose fit.
        for(double sign:{-1.,1.}) {
            auto probe=associate(target,source,initial.compose(Pose::Expmap(d.cwiseProduct(sign*2.*u))),o);
            if(spatial_groups)spatial_groups->assign(probe.rows);
            if(!probe.valid){stable=false;continue;}
            const auto tested=raw_residual(probe.rows,initial,true);
            const Eigen::MatrixXd a=tested.second*d.asDiagonal();const Mat6 ph=a.transpose()*a;
            if(u.dot(ph*u)<.2*value){stable=false;continue;}
            const double change=u.dot(-inverse_information(ph,o)*(a.transpose()*tested.first)-full_step);
            maximum=std::max(maximum,std::abs(change));variance+=.5*change*change;
            out.association_consistency=std::max(out.association_consistency,std::abs(change));
        }
        if(!stable||maximum>.5){++out.direction_support_rejections;continue;}
        // Use the same empirical solution-disagreement model as the visual
        // source. A fixed variance floor is an explicit ablation, not an
        // unconditional per-mode information ceiling applied only to LiDAR.
        const double retained=1./(1.+value*(o.scan_variance_floor+variance));
        projection.push_back(std::sqrt(retained/value)*(j*u).transpose());
    }
    out.projection.resize(projection.size(),out.pairs);
    for(std::size_t k=0;k<projection.size();++k)out.projection.row(k)=projection[k];
    out.sqrt_information=out.projection*raw.second;
    out.cost=.5*(out.projection*raw.first).squaredNorm();
    out.reason=projection.empty()?"no_reliable_icp_direction":"direct_icp_directions";
    return out;
}
} // namespace tracking
