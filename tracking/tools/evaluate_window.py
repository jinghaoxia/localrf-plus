#!/usr/bin/env python3
"""Offline fixed-window and scan-factor evaluation; never used by tracking.

The reference is camera-time body GT. Scan-time GT is a constant-twist SE(3)
interpolation approximation, not a measured scan-time reference. No scale fit is
performed. Factor support describes the supplied model, not calibrated accuracy.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from evaluate import (associate, read_tum, rotation_error_deg,
                      summarize_errors, tilt_error_deg)


def pose(value) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.size != 16:
        raise ValueError("pose must contain 16 row-major values")
    matrix = matrix.reshape(4, 4)
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0) or
            abs(np.linalg.det(rotation) - 1) > 1e-6):
        raise ValueError("invalid rigid pose")
    return matrix


def inverse(matrix: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rotation_jacobian(vector: np.ndarray) -> np.ndarray:
    squared_angle = float(vector @ vector)
    cross = skew(vector)
    if squared_angle < 1e-10:
        a = .5 - squared_angle / 24 + squared_angle ** 2 / 720
        b = 1 / 6 - squared_angle / 120 + squared_angle ** 2 / 5040
    else:
        angle = np.sqrt(squared_angle)
        a = (1 - np.cos(angle)) / squared_angle
        b = (angle - np.sin(angle)) / (squared_angle * angle)
    return np.eye(3) + a * cross + b * cross @ cross


def se3_exp(tangent: np.ndarray) -> np.ndarray:
    tangent = np.asarray(tangent, dtype=float)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(tangent[:3]).as_matrix()
    result[:3, 3] = rotation_jacobian(tangent[:3]) @ tangent[3:]
    return result


def se3_log(matrix: np.ndarray) -> np.ndarray:
    vector = Rotation.from_matrix(matrix[:3, :3]).as_rotvec()
    return np.r_[vector, np.linalg.solve(rotation_jacobian(vector), matrix[:3, 3])]


def timed_pose(poses: dict[int, np.ndarray], support: dict) -> np.ndarray:
    a, b, alpha = int(support["a"]), int(support["b"]), float(support["alpha"])
    if a not in poses or b not in poses or b < a or not np.isfinite(alpha):
        raise ValueError("invalid or missing time support")
    if a == b:
        if alpha != 0:
            raise ValueError("exact-time support must have alpha=0")
        return poses[a]
    return poses[a] @ se3_exp(alpha * se3_log(inverse(poses[a]) @ poses[b]))


def pose_error(estimated: np.ndarray, reference: np.ndarray) -> dict:
    delta = estimated[:3, 3] - reference[:3, 3]
    return {"signed_xyz_m": delta.tolist(), "translation_m": float(np.linalg.norm(delta)),
            "xy_m": float(np.linalg.norm(delta[:2])), "abs_z_m": float(abs(delta[2])),
            "rotation_deg": rotation_error_deg(estimated[:3, :3], reference[:3, :3]),
            "tilt_deg": tilt_error_deg(estimated[:3, :3], reference[:3, :3])}


def evaluate_core(estimated: list[np.ndarray], reference: list[np.ndarray], begin: int) -> dict:
    # Each trajectory's own first pose is removed; all are placed at the same GT
    # first pose. This fixes only the declared core anchor, not a fitted alignment.
    aligned = [reference[0] @ inverse(estimated[0]) @ item for item in estimated]
    errors = [pose_error(a, b) for a, b in zip(aligned, reference)]
    pairs = []
    for index in range(len(estimated) - 1):
        movement = inverse(estimated[index]) @ estimated[index + 1]
        error = pose_error(reference[index] @ movement, reference[index + 1])
        pairs.append({"first": begin + index, "second": begin + index + 1, "error": error})
    length = sum(float(np.linalg.norm(b[:3, 3] - a[:3, 3])) for a, b in zip(estimated, estimated[1:]))
    reference_length = sum(float(np.linalg.norm(b[:3, 3] - a[:3, 3])) for a, b in zip(reference, reference[1:]))
    return {"frames": len(estimated), "metrics": summarize_errors(errors[1:]),
            "terminal_error": errors[-1],
            "adjacent_rpe": {"metrics": summarize_errors([item["error"] for item in pairs]), "pairs": pairs},
            "path": {"estimate_m": length, "reference_m": reference_length,
                     "ratio": length / reference_length if reference_length > 0 else None},
            "per_frame": [{"frame": begin + index, "error": error,
                           "aligned_position_m": aligned[index][:3, 3].tolist()}
                          for index, error in enumerate(errors)]}


def supported_diagnostics(initial: np.ndarray, measurement: np.ndarray, reference: np.ndarray,
                          graph: np.ndarray, information, rank: int, scales: np.ndarray) -> dict | None:
    square_root = np.asarray(information, dtype=float)
    if rank == 0:
        if square_root.size:
            raise ValueError("rank-zero scan must have empty information")
        return None
    if square_root.shape != (rank, 6) or not np.isfinite(square_root).all():
        raise ValueError("scan information shape/rank mismatch")
    _, singular, vt = np.linalg.svd(square_root * scales, full_matrices=False)
    threshold = np.finfo(float).eps * 6 * singular[0]
    actual_rank = int(np.sum(singular > threshold))
    if actual_rank != rank:
        raise ValueError("scan information rows are not independent")
    basis = vt[:rank].T
    initial_delta = se3_log(inverse(measurement) @ initial)
    reference_delta = se3_log(inverse(measurement) @ reference)
    graph_delta = se3_log(inverse(measurement) @ graph)
    quantities = {"initial_error": initial_delta - reference_delta,
                  "measurement_error": -reference_delta,
                  "graph_error": graph_delta - reference_delta,
                  "registration_update": -initial_delta,
                  "graph_update": graph_delta - initial_delta}
    output = {}
    for name, tangent in quantities.items():
        normalized = tangent / scales
        strong = basis @ (basis.T @ normalized)
        weighted = square_root @ tangent
        output[name] = {"tangent_rot_rad_trans_m": tangent.tolist(),
                        "supported_normalized": strong.tolist(),
                        "supported_norm": float(np.linalg.norm(strong)),
                        "weak_norm": float(np.linalg.norm(normalized - strong)),
                        "weighted_residual": weighted.tolist(),
                        "weighted_norm": float(np.linalg.norm(weighted))}
    return {"rank": rank, "normalized_basis_columns": basis.tolist(),
            "coordinates": "Common chart Log(measurement^-1 Z), rotation then translation; error differences are chart differences, not a covariance or exact global geodesic error.",
            "scales_rot_rad_trans_m": scales.tolist(), "quantities": output}


def evaluate(run_path, reference_path) -> dict:
    run = Path(run_path).resolve()
    manifest = yaml.safe_load((run / "manifest.yaml").read_text())
    windows = yaml.safe_load((run / "windows.yaml").read_text())
    if not isinstance(windows, list) or not windows:
        raise ValueError("windows.yaml must contain a nonempty fixed-window run")
    begin, end = int(windows[0]["begin"]), int(windows[0]["end"])
    if begin < 0 or end - begin < 2 or any((int(w["begin"]), int(w["end"])) != (begin, end) for w in windows):
        raise ValueError("evaluation requires one fixed core window")
    if int(manifest["end"]) != end or int(manifest["single_window_start"]) != begin:
        raise ValueError("manifest and fixed window bounds disagree")
    if [int(w["outer"]) for w in windows] != list(range(len(windows))):
        raise ValueError("outer iterations must be consecutive and unique")
    initial = read_tum(run / "initial.tum")
    reference = read_tum(reference_path)
    if len(initial.time_us) != end:
        raise ValueError("initial trajectory must contain the full requested prefix")
    dataset = Path(manifest["dataset"])
    if not dataset.is_absolute():
        raise ValueError("manifest dataset must be an absolute path")
    calibration = yaml.safe_load((dataset / "meta/calib.yaml").read_text())
    extrinsic = pose(calibration["lidar_to_body"]["T_body_lidar"])
    origin = int(calibration["time"]["origin_utc_us"])
    with (dataset / "meta/pairs.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    if len(pairs) < end:
        raise ValueError("pair table does not cover the requested prefix")
    for index in range(end):
        expected = Decimal(int(pairs[index]["camera_utc_us"]) - origin)
        if int(pairs[index]["output_index"]) != index or abs(initial.time_us[index] - expected) > Decimal(1):
            raise ValueError("initial timestamps do not match the original frame indices")
    matches = associate(initial, reference, len(reference.time_us))
    frame_to_reference = {initial_row: reference_row for reference_row, initial_row in matches.items()}
    if any(frame not in frame_to_reference for frame in range(begin, end)):
        raise ValueError("reference is missing a core image timestamp")
    truth = {}
    frontend = {}
    for frame, index in frame_to_reference.items():
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = reference.rotations[index], reference.positions[index]
        truth[frame] = matrix
    for frame in range(end):
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = initial.rotations[frame], initial.positions[frame]
        frontend[frame] = matrix
    scales = np.r_[np.full(3, float(manifest["rotation_scale_rad"])),
                   np.full(3, float(manifest["translation_scale_m"]))]
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("invalid diagnostic scales")
    scan_reports, inputs, outputs = [], [], []
    for window in windows:
        before = [pose(value) for value in window["input_poses"]]
        after = [pose(value) for value in window["output_poses"]]
        if len(before) != end - begin or len(after) != end - begin:
            raise ValueError("window pose count differs from core length")
        inputs.append(before)
        outputs.append(after)
        graph = dict(zip(range(begin, end), after))
        for scan in window.get("scan_reports", []):
            first, second = int(scan["first"]), int(scan["second"])
            if not begin <= first < second < end:
                raise ValueError("scan indices must lie inside the core")
            for key, frame in (("first_support", first), ("second_support", second)):
                support = scan[key]
                a, b, alpha = int(support["a"]), int(support["b"]), float(support["alpha"])
                if not begin <= a <= b < end or not np.isfinite(alpha):
                    raise ValueError("scan support lies outside the core")
                expected_time = int(pairs[frame]["lidar_utc_us"])
                represented = Decimal(int(pairs[a]["camera_utc_us"])) + Decimal(str(alpha)) * (
                    int(pairs[b]["camera_utc_us"]) - int(pairs[a]["camera_utc_us"]))
                if abs(represented - expected_time) > Decimal(1):
                    raise ValueError("scan support does not represent its actual timestamp")
            ya = timed_pose(truth, scan["first_support"]) @ extrinsic
            yb = timed_pose(truth, scan["second_support"]) @ extrinsic
            reference_relative = inverse(ya) @ yb
            graph_relative = inverse(timed_pose(graph, scan["first_support"]) @ extrinsic) @ (
                timed_pose(graph, scan["second_support"]) @ extrinsic)
            direct = scan.get("model") == "direct_point_to_plane"
            if direct:
                predicted = measured = pose(scan["association_pose"])
            else:
                predicted, measured = pose(scan["initial_measurement"]), pose(scan["measurement"])
            rank = int(scan["rank"])
            if rank < 0 or rank > 6:
                raise ValueError("scan rank must be between 0 and 6")
            support = supported_diagnostics(predicted, measured, reference_relative, graph_relative,
                                            scan["sqrt_information"], rank, scales)
            entry = {"outer": int(window["outer"]), "first": first, "second": second,
                                 "rank": rank, "entered_graph": rank > 0, "reason": scan["reason"],
                                 "candidate_diagnostics_only": rank == 0,
                                 "initial_error": pose_error(ya @ predicted, yb),
                                 "measurement_error": pose_error(ya @ measured, yb),
                                 "graph_error": pose_error(ya @ graph_relative, yb),
                                 "reference_relative_pose": reference_relative.reshape(-1).tolist(),
                                 "supported": support}
            if direct:
                entry["model"] = "direct_point_to_plane"
                entry["association_error"] = entry.pop("initial_error")
                entry.pop("measurement_error")
                if support:
                    support["quantities"]["association_error"] = support["quantities"].pop("measurement_error")
                    support["quantities"].pop("registration_update")
                    support["coordinates"] = "Common chart at association_pose; local ICP Jacobian support, no independent ICP motion measurement."
            scan_reports.append(entry)
    core_reference = [truth[frame] for frame in range(begin, end)]
    methods = {"initial": evaluate_core(inputs[0], core_reference, begin),
               "estimate": evaluate_core(outputs[-1], core_reference, begin),
               "frontend_initial": evaluate_core([frontend[frame] for frame in range(begin, end)], core_reference, begin)}
    if "visual_source" in windows[0]:
        source_poses = [pose(x) for x in windows[0]["visual_source"]["poses"]]
        if len(source_poses) != end-begin:
            raise ValueError("visual source pose count differs from core")
        methods["visual_source"] = evaluate_core(source_poses, core_reference, begin)
    return {"schema_version": 2, "run": str(run), "reference": str(Path(reference_path).resolve()),
            "core": [begin, end], "scale_fit": False,
            "alignment": "Remove each method's core-first pose and place it at the common reference core-first pose; no fitted alignment.",
            "axis_note": "Z and tilt use original reference world Z, not measured gravity; core anchor excluded from RMSE.",
            "gt_policy": "Reference is used only in this independent offline evaluator.",
            "scan_reference_note": "Camera-time GT is interpolated/extrapolated with the reported constant-twist SE(3) supports, then composed with T_body_lidar. This is an approximation, not measured scan-time GT.",
            "support_note": "sqrt_information is the estimator's conditional, uncalibrated model. Rank-zero candidates are not effective estimates; their supported diagnostics are null.",
            "methods": methods, "scan_reports": scan_reports,
            "solver": {"reason": windows[-1]["reason"], "converged": bool(windows[-1]["converged"]),
                       "outer_iterations": len(windows)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Fixed-window run directory")
    parser.add_argument("--reference", type=Path, required=True, help="Explicit camera-time body GT TUM")
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new file")
    report = evaluate(args.run, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for name, method in report["methods"].items():
        print(json.dumps({"method": name, "ate_rmse_m": method["metrics"]["ate_m"]["rmse"],
                          "z_rmse_m": method["metrics"]["z_m"]["rmse"],
                          "tilt_rmse_deg": method["metrics"]["tilt_deg"]["rmse"]}))


if __name__ == "__main__":
    main()
