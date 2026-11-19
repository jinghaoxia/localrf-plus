#pragma once
#include "tracking/core.hpp"
#include <Eigen/QR>

// Exact synthetic correspondences with an explicitly chosen local observation
// subspace. Production ICP obtains normals/weights/projection from real scans.
inline tracking::ScanConstraint synthetic_icp(const tracking::Pose& truth,const Eigen::MatrixXd& information) {
    using namespace tracking;
    ScanConstraint scan;scan.first=0;scan.second=1;scan.first_support={0,0,0.,false};scan.second_support={1,1,0.,false};
    scan.reference_pose=truth;
    for(const auto& point:std::vector<Eigen::Vector3d>{{0,0,0},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}})
        for(int axis=0;axis<3;++axis)scan.correspondences.push_back({point,truth.transformFrom(point),Eigen::Vector3d::Unit(axis),1.,false,0});
    scan.projection=Eigen::MatrixXd::Identity(scan.correspondences.size(),scan.correspondences.size());
    const auto raw=icp_residual(scan,truth);
    scan.projection=information*raw.second.completeOrthogonalDecomposition().pseudoInverse();
    scan.sqrt_information=information;return scan;
}
