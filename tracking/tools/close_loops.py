#!/usr/bin/env python3
"""Offline Scan Context + GICP pose graph. Inputs are raw scans and odometry."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import gtsam
import numpy as np
import small_gicp
import yaml
from scipy.spatial.transform import Rotation

from evaluate import read_tum


def read_cloud(path):
    with path.open("rb") as f:
        header = {}
        for line in f:
            words = line.decode("ascii").split()
            if words and not words[0].startswith("#"):
                header[words[0]] = words[1:]
            if words[:1] == ["DATA"]:
                break
        if (header.get("DATA") != ["binary"] or header.get("FIELDS") != ["x", "y", "z", "intensity"]
                or header.get("TYPE") != ["F"] * 4 or header.get("SIZE") != ["4"] * 4):
            raise ValueError(f"unsupported HDL-32 PCD layout at {path}")
        count = int(header["POINTS"][0])
        points = np.fromfile(f, dtype="<f4", count=4*count).reshape(count, 4)[:, :3]
    radius = np.linalg.norm(points[:, :2], axis=1)
    return np.ascontiguousarray(points[(radius >= 2) & (radius < 40)], dtype=float)


def descriptor(points, height):
    radius = np.linalg.norm(points[:, :2], axis=1)
    ring = (radius / 2).astype(int)
    azimuth = np.arctan2(points[:, 1], points[:, 0]) % (2*np.pi)
    sector = np.minimum((azimuth * 60 / (2*np.pi)).astype(int), 59)
    grid = np.full((20, 60), -np.inf)
    np.maximum.at(grid, (ring, sector), points[:, 2]+height)
    grid[~np.isfinite(grid)] = 0
    return grid


def compare_context(target, source):
    # Compare all circular shifts with cosine distance on occupied sectors.
    t = target / np.maximum(1e-12, np.linalg.norm(target, axis=0))
    s = source / np.maximum(1e-12, np.linalg.norm(source, axis=0))
    scores = []
    for k in range(60):
        shifted = np.roll(s, k, axis=1)
        valid = np.any(t != 0, axis=0) & np.any(shifted != 0, axis=0)
        scores.append(np.sum(t[:, valid] * shifted[:, valid])/max(1, valid.sum()))
    shift = int(np.argmax(scores))
    return 1-scores[shift], shift*2*np.pi/60


def close_loops(dataset, tracking, out):
    out.mkdir(parents=True, exist_ok=False)
    odom = read_tum(tracking/"trajectory.tum")
    full = read_tum(tracking/"diagnostic_all_states.tum")
    indices = {t: i for i, t in enumerate(full.time_us)}
    frames = np.array([indices[t] for t in odom.time_us])
    if len(frames) == 0 or frames[0] != 0:
        raise ValueError("anchored odometry required")
    all_poses = [gtsam.Pose3(gtsam.Rot3(r), t) for r, t in zip(full.rotations, full.positions)]
    poses = [all_poses[f] for f in frames]
    pairs = np.genfromtxt(dataset/"meta/pairs.csv", delimiter=",", names=True, dtype=np.int64)[:len(all_poses)]
    calib = yaml.safe_load((dataset/"meta/calib.yaml").read_text())
    if not np.array_equal(pairs["camera_utc_us"]-calib["time"]["origin_utc_us"],
                          np.array(full.time_us,dtype=float).round().astype(np.int64)):
        raise ValueError("scan pairing differs from odometry")
    ext = gtsam.Pose3(np.array(calib["lidar_to_body"]["T_body_lidar"]))
    # Recover each scan-time pose from the estimator's constant-twist time model.
    def scaled(p, a):
        return gtsam.Pose3.Expmap(a * gtsam.Pose3.Logmap(p))
    ds = np.diff(pairs["lidar_utc_us"])
    dt = np.diff(pairs["camera_utc_us"])
    offset = pairs["camera_utc_us"]-pairs["lidar_utc_us"]
    first = scaled(ext.between(all_poses[1].compose(ext)), ds[0]/dt[0])
    scan = [ext.compose(scaled(first, offset[0]/ds[0])).compose(ext.inverse()).inverse().compose(ext)]
    for f in range(1,len(all_poses)):
        delta = scaled(scan[-1].between(all_poses[f].compose(ext)), ds[f-1]/(ds[f-1]+offset[f]))
        scan.append(scan[-1].compose(delta))
    @lru_cache(maxsize=12)
    def cloud(f):
        return read_cloud(dataset/"pcd"/f"{f:05d}.pcd")

    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    for k,p in enumerate(poses):
        values.insert(k,p)
        if k:
            sigma = np.array([.005]*3+[.025]*3) * np.sqrt(frames[k]-frames[k-1])
            graph.add(gtsam.BetweenFactorPose3(k-1,k,poses[k-1].between(p),
                                               gtsam.noiseModel.Diagonal.Sigmas(sigma)))
    graph.add(gtsam.PriorFactorPose3(0,poses[0],gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    loop_noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),
                    gtsam.noiseModel.Diagonal.Sigmas(np.array([.035]*3+[.25]*3)))
    keys = np.flatnonzero(frames % 20 == 0)
    contexts, rings = [], []
    last = -100
    with (out/"candidates.csv").open("x") as stream:
        log = csv.writer(stream)
        log.writerow(["frame","past","context_distance","overlap","cycle_m","cycle_deg","accepted"])
        for n,k in enumerate(keys):
            f = frames[k]
            ctx = descriptor(cloud(f), ext.z())
            contexts.append(ctx)
            rings.append(ctx.mean(axis=1))
            eligible = np.flatnonzero((frames[keys[:n]] <= f-500) &
                (np.linalg.norm(odom.positions[keys[:n],:2]-odom.positions[k,:2],axis=1) < 20))
            if not len(eligible) or f-last < 80: continue
            d = np.linalg.norm(np.asarray(rings)[eligible]-rings[-1], axis=1)
            best = min((*compare_context(contexts[m],ctx), keys[m]) for m in eligible[np.argsort(d)[:5]])
            score,yaw,j = best
            past = frames[j]
            relative = scan[past].between(scan[f]).matrix()
            rpy = Rotation.from_matrix(relative[:3,:3]).as_euler("xyz")
            rpy[2] = yaw
            relative[:3,:3] = Rotation.from_euler("xyz",rpy).as_matrix()
            t,tree = small_gicp.preprocess_points(cloud(past),.4)
            s,stree = small_gicp.preprocess_points(cloud(f),.4)
            kw = dict(max_correspondence_distance=1.5,max_iterations=50,num_threads=1)
            fw = small_gicp.align(t,s,tree,relative,**kw)
            bw = small_gicp.align(s,t,stree,np.linalg.inv(relative),**kw)
            cycle = fw.T_target_source @ bw.T_target_source
            cm = np.linalg.norm(cycle[:3,3])
            cr = np.degrees(Rotation.from_matrix(cycle[:3,:3]).magnitude())
            overlap = min(fw.num_inliers/s.size(),bw.num_inliers/t.size())
            accept = fw.converged and bw.converged and overlap>.75 and cm<.25 and cr<2
            log.writerow([f,past,score,overlap,cm,cr,int(accept)])
            if accept:
                measure = poses[j].between(scan[past]).compose(gtsam.Pose3(fw.T_target_source))
                measure = measure.compose(scan[f].between(poses[k]))
                graph.add(gtsam.BetweenFactorPose3(j,k,measure,loop_noise))
                last = f
    optimized = gtsam.LevenbergMarquardtOptimizer(graph,values).optimize()
    with (out/"trajectory.tum").open("x") as stream:
        for k,stamp in enumerate(odom.time_us):
            mat = optimized.atPose3(k).matrix()
            q = Rotation.from_matrix(mat[:3,:3]).as_quat()
            stream.write(f"{stamp/1000000:.9f} " + " ".join(f"{x:.9f}" for x in [*mat[:3,3],*q]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset", "tracking", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    args = parser.parse_args()
    close_loops(args.dataset, args.tracking, args.out)
