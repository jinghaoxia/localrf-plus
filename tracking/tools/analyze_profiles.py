#!/usr/bin/env python3
"""Independent GT overlay for observation profiles; never imported by tracking."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import associate, read_tum
from evaluate_window import inverse, pose, timed_pose


def analyze(directory, reference_path):
    metadata = yaml.load((directory / 'profile.yaml').read_text(), Loader=yaml.CSafeLoader)
    initial = read_tum(Path(metadata['source_run']) / 'initial.tum')
    reference = read_tum(reference_path)
    pairs = associate(initial, reference, len(reference.time_us))
    truth = {}
    for reference_index, image_index in pairs.items():
        matrix = np.eye(4)
        matrix[:3, :3] = reference.rotations[reference_index]
        matrix[:3, 3] = reference.positions[reference_index]
        truth[image_index] = matrix
    true_relative = inverse(timed_pose(truth, metadata['target_first_support'])) @ timed_pose(truth, metadata['target_second_support'])
    chart_reference = pose(metadata['reference_relative_rotation'])
    truth_coordinates = np.degrees(Rotation.from_matrix(chart_reference[:3, :3].T @ true_relative[:3, :3]).as_rotvec())
    rows = list(csv.DictReader((directory / 'profile.csv').open()))
    saved_states = {(int(r['axis']), r['method'], round(float(r['angle_deg']), 8)): r['poses']
                    for r in metadata['profiles']}
    source_states = np.asarray(metadata['source_poses']).reshape(-1, 4, 4)
    groups = {}
    for row in rows:
        converted = {key: (value if key in ('method', 'reason') else float(value)) for key, value in row.items()}
        groups.setdefault((int(row['axis']), row['method']), []).append(converted)
    summary = dict(profile=str(directory.resolve()), reference=str(Path(reference_path).resolve()),
                   reference_note='GT is only an offline overlay. Scan-time body poses use camera-time GT constant-twist interpolation, an approximation.',
                   coordinate=metadata['coordinate'], gt_chart_degrees=truth_coordinates.tolist(),
                   source_reproduction_max_pose_log_norm=metadata['source_reproduction_max_pose_log_norm'],
                   association_policy=metadata['association_policy'], profiles=[])
    figure, axes = plt.subplots(2, 3, figsize=(13, 6), constrained_layout=True)
    for axis in range(2):
        for col, methods in enumerate((('VR_raw', 'VR_model'), ('L_geometry', 'L_model'), ('joint_geometry', 'joint_model'))):
            panel = axes[axis, col]
            for method in methods:
                samples = sorted(groups[(axis, method)], key=lambda x: x['angle_deg'])
                angles = np.array([r['angle_deg'] for r in samples])
                costs = np.array([r['cost'] for r in samples])
                index = int(np.argmin(costs))
                spread = float(np.ptp(costs))
                normalized = (costs - costs.min()) / spread if spread > 1e-6 else np.zeros_like(costs)
                label = method + (' (flat <1e-6)' if spread <= 1e-6 else '')
                panel.plot(angles, normalized, '.-', label=label)
                invalid = np.array([r['range_domain_invalid'] > 0 for r in samples])
                if invalid.any():
                    panel.scatter(angles[invalid], normalized[invalid], marker='x', s=30, color='red')
                nearest = int(np.argmin(abs(angles-truth_coordinates[axis])))
                minimum_states = np.asarray(saved_states[(axis, method, round(float(angles[index]), 8))]).reshape(-1, 4, 4)
                rotation_changes = np.degrees(Rotation.from_matrix(np.transpose(source_states[:, :3, :3], (0, 2, 1)) @ minimum_states[:, :3, :3]).magnitude())
                translations = np.linalg.norm(minimum_states[:, :3, 3] - source_states[:, :3, 3], axis=1)
                item = dict(axis=axis, method=method, grid_minimum_angle_deg=float(angles[index]),
                            gt_chart_deg=float(truth_coordinates[axis]), grid_spacing_deg=float(np.min(np.diff(angles))),
                            grid_minimum_minus_gt_deg=float(angles[index]-truth_coordinates[axis]),
                            minimum_at_grid_boundary=bool(index in (0, len(angles)-1)),
                            cost_range=spread, minimum_cost=float(costs[index]),
                            flat_cost_below_1e_minus6=bool(spread <= 1e-6),
                            angles_within_1e_minus6_of_grid_minimum=[float(a) for a, value in zip(angles, costs) if value-costs.min() <= 1e-6],
                            minimum_max_pose_rotation_change_deg=float(rotation_changes.max()),
                            minimum_max_pose_translation_change_m=float(translations.max()),
                            iteration_limit_samples=sum(r['reason'] == 'iteration_limit' for r in samples),
                            source_zero_cost=float(costs[np.argmin(abs(angles))]),
                            minimum_solver_reason=samples[index]['reason'],
                            minimum_gradient=samples[index]['gradient'], minimum_r_domain_invalid=samples[index]['range_domain_invalid'],
                            nearest_gt_grid_cost=float(costs[nearest]),
                            icp_points_range=[min(r['icp_points'] for r in samples), max(r['icp_points'] for r in samples)],
                            refreshed_icp_points_range=[min(r['refresh_icp_points'] for r in samples), max(r['refresh_icp_points'] for r in samples)],
                            refreshed_range_count_range=[min(r['refresh_ranges'] for r in samples), max(r['refresh_ranges'] for r in samples)],
                            maximum_profile_constraint_error_rad=max(abs(r['profile_error_rad']) for r in samples))
                summary['profiles'].append(item)
            panel.axvline(truth_coordinates[axis], color='black', linestyle='--', label='GT reference')
            panel.axvline(0, color='gray', linewidth=.7)
            panel.set_xlabel(f"{'x / roll-like' if axis == 0 else 'y / pitch-like'} coordinate (deg)")
            panel.set_ylabel('Per-curve normalized cost increase')
            panel.grid(alpha=.25)
            panel.legend(fontsize=8)
    figure.suptitle(f"{Path(metadata['dataset']).name} [{metadata['begin']},{metadata['end']}) {metadata['target']} target\n"
                   'Fixed-association local nuisance profile; red x: outside source R domain; each curve scaled separately')
    figure.savefig(directory / 'profile.png', dpi=180)
    plt.close(figure)
    if Path(metadata['dataset']).name == '223':
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
        colors = {'VR_raw': '#1f77b4', 'L_geometry': '#ff7f0e',
                  'joint_geometry': '#2ca02c', 'joint_model': '#9467bd'}
        for axis, panel in enumerate(axes):
            for method, color in colors.items():
                samples = sorted(groups[(axis, method)], key=lambda x: x['angle_deg'])
                angles = np.array([r['angle_deg'] for r in samples])
                costs = np.array([r['cost'] for r in samples])
                spread = float(np.ptp(costs))
                normalized = (costs-costs.min()) / spread if spread > 1e-6 else np.zeros_like(costs)
                panel.plot(angles, normalized, '.-', color=color, label=method)
                outside = np.array([r['range_domain_invalid'] > 0 for r in samples])
                panel.scatter(angles[outside], normalized[outside], marker='x', color='red', s=25, zorder=4)
            panel.axvline(truth_coordinates[axis], color='black', linestyle='--', label='GT reference')
            panel.plot([], [], linestyle='none', marker='x', color='red', label='Outside source R domain')
            panel.set_xlabel(f"{'x / roll-like' if axis == 0 else 'y / pitch-like'} coordinate (deg)")
            panel.set_ylabel('Per-curve normalized cost increase')
            panel.grid(alpha=.25)
            panel.legend(fontsize=8)
        figure.suptitle('223 [20,25), scan-time pair 21 to 22; grid 0.1 deg\n'
                       'Fixed-association local nuisance profiles; each curve scaled separately (heights do not compare weights)')
        figure.savefig(directory / 'profile_focus.png', dpi=180)
        plt.close(figure)
    (directory / 'analysis.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.profile, args.reference)
    print('GT chart deg', result['gt_chart_degrees'])
    for row in result['profiles']:
        print(row['axis'], row['method'], 'minimum', row['grid_minimum_angle_deg'], 'GT', round(row['gt_chart_deg'], 6),
              'cost_range', round(row['cost_range'], 6), 'gradient', round(row['minimum_gradient'], 6),
              'outside_R', row['minimum_r_domain_invalid'], 'reason', row['minimum_solver_reason'])


if __name__ == '__main__':
    main()
