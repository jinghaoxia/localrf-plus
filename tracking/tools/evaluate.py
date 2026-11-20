#!/usr/bin/env python3
"""Explicit, offline TUM evaluation. Never imported by the tracking estimator.

Coordinates and scale are used as supplied. Reference timestamps define frame
indices; missing estimates are reported and never bridged for relative errors.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Trajectory:
    path: Path
    time_us: list[Decimal]
    positions: np.ndarray
    rotations: np.ndarray


def read_tum(path: str | Path) -> Trajectory:
    path = Path(path)
    times, positions, quaternions = [], [], []
    previous = None
    rounded_seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) != 8:
                raise ValueError(f"{path}:{number}: expected timestamp tx ty tz qx qy qz qw")
            try:
                timestamp = Decimal(fields[0]) * Decimal(1000000)
                values = np.asarray([float(value) for value in fields[1:]], dtype=float)
            except (InvalidOperation, ValueError) as error:
                raise ValueError(f"{path}:{number}: invalid numeric field") from error
            if not timestamp.is_finite() or not np.isfinite(values).all():
                raise ValueError(f"{path}:{number}: nonfinite timestamp or pose")
            rounded = int(timestamp.to_integral_value(rounding=ROUND_HALF_EVEN))
            if rounded in rounded_seen or (previous is not None and timestamp <= previous):
                raise ValueError(f"{path}:{number}: duplicate or nonmonotonic timestamp")
            norm = np.linalg.norm(values[3:])
            if abs(norm - 1.0) > 1e-3:
                raise ValueError(f"{path}:{number}: quaternion is not unit length")
            rounded_seen.add(rounded)
            previous = timestamp
            times.append(timestamp)
            positions.append(values[:3])
            quaternions.append(values[3:] / norm)
    rotations = (Rotation.from_quat(np.asarray(quaternions)).as_matrix()
                 if quaternions else np.empty((0, 3, 3)))
    return Trajectory(path.resolve(), times,
                      np.asarray(positions, dtype=float).reshape((-1, 3)), rotations)


def associate(estimate: Trajectory, reference: Trajectory, end: int) -> dict[int, int]:
    """Unique <= 1 us matching; Decimal prevents float rounding of epoch time."""
    matches = {}
    cursor = 0
    tolerance = Decimal(1)
    times = reference.time_us
    for estimate_index, timestamp in enumerate(estimate.time_us):
        while cursor < end and times[cursor] < timestamp - tolerance:
            cursor += 1
        candidates = []
        candidate = cursor
        while candidate < end and times[candidate] <= timestamp + tolerance:
            if abs(times[candidate] - timestamp) <= tolerance:
                candidates.append(candidate)
            candidate += 1
        if len(candidates) > 1:
            raise ValueError("timestamp matching is ambiguous within the 1 us tolerance")
        if not candidates:
            continue
        index = candidates[0]
        if index in matches:
            raise ValueError("multiple estimates match one reference timestamp")
        matches[index] = estimate_index
    return matches


def statistics(values) -> dict:
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"count": 0, "rmse": None, "mean": None, "median": None, "max": None}
    if not np.isfinite(values).all():
        raise ValueError("nonfinite evaluation statistic")
    return {"count": int(values.size), "rmse": float(np.sqrt(np.mean(values ** 2))),
            "mean": float(np.mean(values)), "median": float(np.median(values)),
            "max": float(np.max(values))}


def rotation_error_deg(estimated: np.ndarray, reference: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_matrix(reference.T @ estimated).magnitude()))


def tilt_error_deg(estimated: np.ndarray, reference: np.ndarray) -> float:
    # R^T * original-world Z: insensitive to left multiplication by world yaw.
    a, b = estimated[2, :], reference[2, :]
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def error_at(estimate: Trajectory, reference: Trajectory, frame: int, row: int) -> dict:
    delta = estimate.positions[row] - reference.positions[frame]
    return {"signed_xyz_m": delta.tolist(), "translation_m": float(np.linalg.norm(delta)),
            "xy_m": float(np.linalg.norm(delta[:2])), "abs_z_m": float(abs(delta[2])),
            "rotation_deg": rotation_error_deg(estimate.rotations[row], reference.rotations[frame]),
            "tilt_deg": tilt_error_deg(estimate.rotations[row], reference.rotations[frame])}


def summarize_errors(errors: list[dict]) -> dict:
    return {"ate_m": statistics([item["translation_m"] for item in errors]),
            "xy_m": statistics([item["xy_m"] for item in errors]),
            "z_m": statistics([item["abs_z_m"] for item in errors]),
            "axis_signed_m": {axis: statistics([item["signed_xyz_m"][k] for item in errors])
                              for k, axis in enumerate(("x", "y", "z"))},
            "rotation_deg": statistics([item["rotation_deg"] for item in errors]),
            "tilt_deg": statistics([item["tilt_deg"] for item in errors])}


def distance_rpe(estimate: Trajectory, reference: Trajectory, end: int, matches: dict) -> dict:
    """Use the first GT endpoint reaching L, normalize by actual traversed length."""
    edges = np.linalg.norm(np.diff(reference.positions[:end], axis=0), axis=1)
    arc = np.r_[0., np.cumsum(edges)]
    missing = np.cumsum([i not in matches for i in range(end)])
    result = {}
    for length in (1, 10, 50):
        starts = np.arange(end)
        stops = np.searchsorted(arc, arc + length)
        reachable = stops < end
        starts, stops = starts[reachable], stops[reachable]
        eligible = len(starts)
        complete = np.array([i in matches and missing[j] == missing[i]
                             for i, j in zip(starts, stops)], dtype=bool)
        starts, stops = starts[complete], stops[complete]
        translations, rotations = [], []
        for i, j in zip(starts, stops):
            a, b = matches[i], matches[j]
            re, rg = estimate.rotations[a].T, reference.rotations[i].T
            te = re @ (estimate.positions[b] - estimate.positions[a])
            tg = rg @ (reference.positions[j] - reference.positions[i])
            distance = arc[j] - arc[i]
            translations.append(100 * np.linalg.norm(te - tg) / distance)
            rotations.append(rotation_error_deg(re @ estimate.rotations[b],
                                                rg @ reference.rotations[j]) / distance)
        result[str(length)] = {"eligible_segments": eligible, "scored_segments": len(starts),
                               "translation_percent": statistics(translations),
                               "rotation_deg_per_m": statistics(rotations)}
    return result


def evaluate_method(estimate: Trajectory, reference: Trajectory, end: int) -> tuple[dict, dict]:
    matches = associate(estimate, reference, end)
    indices = sorted(matches)
    errors = {i: error_at(estimate, reference, i, matches[i]) for i in indices}
    scored = [errors[i] for i in indices if i != 0]
    relative = {}
    for gap in (1, 5):
        pairs = []
        for first in indices:
            second = first + gap
            if second not in matches:
                continue
            a, b = matches[first], matches[second]
            ra, rb = estimate.rotations[a], estimate.rotations[b]
            ga, gb = reference.rotations[first], reference.rotations[second]
            estimated_rotation, reference_rotation = ra.T @ rb, ga.T @ gb
            estimated_translation = ra.T @ (estimate.positions[b] - estimate.positions[a])
            reference_translation = ga.T @ (reference.positions[second] - reference.positions[first])
            pairs.append({"first": first, "second": second,
                          "translation_m": float(np.linalg.norm(estimated_translation - reference_translation)),
                          "rotation_deg": rotation_error_deg(estimated_rotation, reference_rotation),
                          # Put both relative rotations at the same reference
                          # start orientation before measuring original-world tilt.
                          "tilt_deg": tilt_error_deg(ga @ estimated_rotation, gb)})
        relative[str(gap)] = {"pairs": pairs, "translation_m": statistics([p["translation_m"] for p in pairs]),
                              "rotation_deg": statistics([p["rotation_deg"] for p in pairs]),
                              "tilt_deg": statistics([p["tilt_deg"] for p in pairs]),
                              "tilt_axis": "original-world Z; relative rotations share the reference first orientation"}
    edges = [(i, i + 1) for i in indices if i + 1 in matches]
    estimated_length = sum(float(np.linalg.norm(estimate.positions[matches[b]] - estimate.positions[matches[a]]))
                           for a, b in edges)
    reference_length = sum(float(np.linalg.norm(reference.positions[b] - reference.positions[a])) for a, b in edges)
    complete = len(matches) == end
    path = {"consecutive_reference_edges": len(edges), "full_prefix": complete,
            "estimate_supported_edges_m": estimated_length, "reference_supported_edges_m": reference_length,
            "supported_edges_ratio": estimated_length / reference_length if reference_length > 0 else None,
            "full_prefix_ratio": estimated_length / reference_length if complete and reference_length > 0 else None}
    result = {"status": "evaluated" if scored else "no_nonanchor_samples", "trajectory": str(estimate.path),
              "planned_frames": end, "matched_frames": len(matches), "coverage": len(matches) / end,
              "missing_indices": [i for i in range(end) if i not in matches],
              "unmatched_estimate_rows": len(estimate.time_us) - len(matches),
              "anchor_present": 0 in matches, "metrics": summarize_errors(scored), "path": path,
              "rpe_by_reference_distance_m": distance_rpe(estimate, reference, end, matches),
              "terminal_error": errors.get(end - 1), "rpe_by_reference_index_gap": relative,
              "per_frame": [{"index": i, "timestamp_s": float(reference.time_us[i] / Decimal(1000000)),
                             "estimate_position_m": estimate.positions[matches[i]].tolist(),
                             "reference_position_m": reference.positions[i].tolist(), "error": errors[i]}
                            for i in indices]}
    return result, errors


def evaluate(initial_path, estimate_path, reference_path, end: int) -> dict:
    reference = read_tum(reference_path)
    if not 2 <= end <= len(reference.time_us):
        raise ValueError("end must select at least two reference frames and not exceed the reference length")
    methods, errors = {}, {}
    for name, path in (("initial", initial_path), ("estimate", estimate_path)):
        methods[name], errors[name] = evaluate_method(read_tum(path), reference, end)
    common = sorted((errors["initial"].keys() & errors["estimate"].keys()) - {0})
    return {"schema_version": 1, "reference": str(Path(reference_path).resolve()),
            "frame_range": [0, end], "timestamp_tolerance_us": 1, "alignment": "none",
            "scale_fit": False, "interpolation": "none", "anchor_excluded_from_metrics": True,
            "coordinate_note": "Supplied original-world body poses; Z/tilt use original world Z, not measured gravity.",
            "gt_policy": "Reference used only in this independent offline tool, never by tracking.",
            "interpretation": "Trajectory existence and lower residuals do not establish convergence or reliability. Read tracking status separately.",
            "methods": methods, "common_nonanchor_indices": common,
            "common_coverage_metrics": {name: summarize_errors([errors[name][i] for i in common])
                                        for name in methods}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--estimate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--end", type=int, required=True, help="Exclusive reference frame bound; no time or scale fitting")
    parser.add_argument("--out", type=Path, required=True, help="New JSON path; existing output is never overwritten")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new file")
    report = evaluate(args.initial, args.estimate, args.reference, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for name, method in report["methods"].items():
        print(json.dumps({"method": name, "matched_frames": method["matched_frames"],
                          "ate_rmse_m": method["metrics"]["ate_m"]["rmse"],
                          "z_rmse_m": method["metrics"]["z_m"]["rmse"],
                          "tilt_rmse_deg": method["metrics"]["tilt_deg"]["rmse"]}))


if __name__ == "__main__":
    main()
