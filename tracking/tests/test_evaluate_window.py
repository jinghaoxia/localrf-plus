"""Synthetic contracts for fixed-core and scan-factor offline evaluation."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


TOOL = Path(__file__).resolve().parents[1] / "tools" / "evaluate_window.py"
sys.path.insert(0, str(TOOL.parent))
spec = importlib.util.spec_from_file_location("tracking_evaluate_window", TOOL)
evaluation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluation
spec.loader.exec_module(evaluation)


class WindowEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.dataset = self.root / "data"
        (self.dataset / "meta").mkdir(parents=True)
        self.reference = self.root / "reference.tum"
        self.begin, self.end = 1, 4
        self.truth = [evaluation.se3_exp(np.array([.01, -.02, .03, .2, .03, .01]) * i) for i in range(6)]
        self.extrinsic = evaluation.se3_exp(np.array([.12, -.05, .08, .25, -.1, 1.2]))
        self.manifest = {"dataset": str(self.dataset), "end": self.end,
                         "single_window_start": self.begin,
                         "rotation_scale_rad": np.pi / 180, "translation_scale_m": .05}
        calibration = {"time": {"origin_utc_us": 2000000},
                       "lidar_to_body": {"T_body_lidar": self.extrinsic.tolist()}}
        (self.dataset / "meta/calib.yaml").write_text(yaml.safe_dump(calibration))
        self.pair_text = "output_index,camera_utc_us,lidar_utc_us\n" + "".join(
            f"{i},{2093057 + i * 500000},{2193057 + i * 500000}\n" for i in range(6))
        (self.dataset / "meta/pairs.csv").write_text(self.pair_text)
        self.write_tum(self.reference, self.truth)
        self.write_tum(self.run / "initial.tum", self.truth[:self.end])
        before = [value.reshape(-1).tolist() for value in self.truth[self.begin:self.end]]
        a = {"a": 1, "b": 2, "alpha": .2, "extrapolated": False}
        b = {"a": 2, "b": 3, "alpha": .2, "extrapolated": False}
        poses = dict(enumerate(self.truth))
        ya, yb = (evaluation.timed_pose(poses, support) @ self.extrinsic for support in (a, b))
        measurement = evaluation.inverse(ya) @ yb
        self.scan = {"first": 1, "second": 2, "first_support": a, "second_support": b,
                     "initial_measurement": measurement.reshape(-1).tolist(),
                     "measurement": measurement.reshape(-1).tolist(), "rank": 1,
                     "sqrt_information": [[0, 0, 0, 20, 0, 0]], "reason": "supported_partial_scan_motion"}
        self.windows = [{"begin": self.begin, "end": self.end, "outer": 0,
                         "input_poses": before, "output_poses": before,
                         "reason": "supported_gradient_tolerance", "converged": True,
                         "scan_reports": [self.scan]}]
        self.write_run()

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_tum(path, poses):
        rows = []
        for index, matrix in enumerate(poses):
            quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
            values = np.r_[matrix[:3, 3], quaternion]
            rows.append(f"{.093057 + .5 * index:.6f} " + " ".join(f"{value:.17g}" for value in values))
        path.write_text("\n".join(rows) + "\n")

    def write_run(self):
        (self.run / "manifest.yaml").write_text(yaml.safe_dump(self.manifest))
        (self.run / "windows.yaml").write_text(yaml.safe_dump(self.windows))

    def evaluate(self):
        self.write_run()
        return evaluation.evaluate(self.run, self.reference)

    def test_se3_log_exp_screw_interpolation_and_negative_support(self):
        for vector in ([1e-9, -2e-9, 3e-9, .3, -.2, .1],
                       [.4, -.2, .3, .7, .8, -.2], [np.pi - 1e-5, 0, 0, .3, .2, .7]):
            vector = np.asarray(vector)
            np.testing.assert_allclose(evaluation.se3_log(evaluation.se3_exp(vector)), vector, atol=2e-10)
        generator = np.array([.2, -.4, .3, .5, -.1, .7])
        poses = {0: evaluation.se3_exp(.4 * generator), 1: evaluation.se3_exp(1.2 * generator)}
        for alpha in (.25, -.2):
            actual = evaluation.timed_pose(poses, {"a": 0, "b": 1, "alpha": alpha})
            np.testing.assert_allclose(actual, evaluation.se3_exp((.4 + .8 * alpha) * generator), atol=1e-12)
        self.assertGreater(np.linalg.norm(evaluation.se3_exp(generator)[:3, 3] - generator[3:]), .01)

    def test_core_first_anchor_removed_without_scale_fit(self):
        reference = []
        for i in range(4):
            matrix = np.eye(4)
            matrix[:3, 3] = [2 + i, 0, .2 * i]
            reference.append(matrix)
        offset = evaluation.se3_exp(np.array([.3, -.2, .4, 10, 20, 30]))
        estimate = []
        for matrix in reference:
            doubled = matrix.copy()
            doubled[:3, 3] *= 2
            estimate.append(offset @ doubled)
        result = evaluation.evaluate_core(estimate, reference, 20)
        self.assertAlmostEqual(result["path"]["ratio"], 2)
        self.assertEqual(result["metrics"]["ate_m"]["count"], 3)
        self.assertAlmostEqual(result["terminal_error"]["signed_xyz_m"][2], .6)
        self.assertAlmostEqual(result["per_frame"][0]["error"]["translation_m"], 0)
        self.assertEqual(result["adjacent_rpe"]["pairs"][0]["first"], 20)

    def test_tilt_axis_is_original_world_even_for_tilted_core_anchor(self):
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("xyz", [35, 20, 10], degrees=True).as_matrix()
        heading = np.eye(4)
        heading[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix()
        result = evaluation.evaluate_core([start, heading @ start], [start, start], 20)
        self.assertAlmostEqual(result["terminal_error"]["rotation_deg"], 30, places=10)
        self.assertAlmostEqual(result["terminal_error"]["tilt_deg"], 0, places=10)
        self.assertAlmostEqual(result["adjacent_rpe"]["metrics"]["tilt_deg"]["rmse"], 0, places=10)
        self.assertIsNone(result["path"]["ratio"])

    def test_scan_reference_uses_actual_time_and_full_extrinsic(self):
        report = self.evaluate()
        self.assertEqual(report["core"], [1, 4])
        self.assertFalse(report["scale_fit"])
        scan = report["scan_reports"][0]
        self.assertTrue(scan["entered_graph"])
        self.assertAlmostEqual(scan["measurement_error"]["translation_m"], 0, places=12)
        self.assertAlmostEqual(scan["measurement_error"]["tilt_deg"], 0, places=10)
        candidate = evaluation.pose(self.scan["measurement"])
        body_relative = evaluation.inverse(self.truth[1]) @ self.truth[2]
        self.assertGreater(np.linalg.norm(candidate[:3, 3] - body_relative[:3, 3]), .01)
        self.scan["first_support"]["alpha"] = .25
        with self.assertRaisesRegex(ValueError, "actual timestamp"):
            self.evaluate()

    def test_direct_icp_does_not_invent_independent_measurement_accuracy(self):
        self.scan["model"] = "direct_point_to_plane"
        self.scan["association_pose"] = self.scan.pop("initial_measurement")
        self.scan.pop("measurement")
        self.windows[0]["visual_source"] = {"poses": self.windows[0]["input_poses"]}
        report = self.evaluate()
        scan = report["scan_reports"][0]
        self.assertIn("association_error", scan)
        self.assertNotIn("measurement_error", scan)
        self.assertNotIn("registration_update", scan["supported"]["quantities"])
        self.assertAlmostEqual(report["methods"]["visual_source"]["metrics"]["ate_m"]["rmse"], 0)

    def test_supported_subspace_excludes_weak_error_and_rank_zero_is_not_success(self):
        identity = np.eye(4)
        measured = evaluation.se3_exp(np.array([0, 0, 0, 0, .3, 0]))
        scales = np.r_[np.full(3, np.pi / 180), np.full(3, .05)]
        result = evaluation.supported_diagnostics(identity, measured, identity, identity,
                                                  [[0, 0, 0, 20, 0, 0]], 1, scales)
        error = result["quantities"]["measurement_error"]
        self.assertAlmostEqual(error["supported_norm"], 0)
        self.assertAlmostEqual(error["weak_norm"], 6)
        measured_x = evaluation.se3_exp(np.array([0, 0, 0, .1, 0, 0]))
        result = evaluation.supported_diagnostics(identity, measured_x, identity, identity,
                                                  [[0, 0, 0, 20, 0, 0]], 1, scales)
        self.assertAlmostEqual(result["quantities"]["measurement_error"]["supported_norm"], 2)
        self.scan.update(rank=0, sqrt_information=[], reason="no_supported_direction")
        report = self.evaluate()["scan_reports"][0]
        self.assertFalse(report["entered_graph"])
        self.assertTrue(report["candidate_diagnostics_only"])
        self.assertIsNone(report["supported"])
        json.dumps(report, allow_nan=False)

    def test_strict_timestamp_and_missing_reference_are_not_interpolated_silently(self):
        path = self.run / "initial.tum"
        original = path.read_text()
        path.write_text(original.replace("0.593057", "0.593059"))
        with self.assertRaisesRegex(ValueError, "original frame indices"):
            self.evaluate()
        path.write_text(original)
        rows = self.reference.read_text().splitlines()
        self.reference.write_text("\n".join(rows[:2] + rows[3:]) + "\n")
        with self.assertRaisesRegex(ValueError, "missing a core"):
            self.evaluate()

    def test_artifact_validation_and_outer_iterations_use_first_input_last_output(self):
        bad = np.eye(4)
        bad[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "invalid rigid"):
            evaluation.pose(bad)
        self.scan["sqrt_information"] = [[0, 0, 0, 0, 0, 0]]
        with self.assertRaisesRegex(ValueError, "not independent"):
            self.evaluate()
        self.scan["sqrt_information"] = [[0, 0, 0, 20, 0, 0]]
        last = dict(self.windows[0])
        last.update(outer=1, scan_reports=[], reason="cost_stagnation", converged=False)
        last["output_poses"] = [list(value) for value in last["output_poses"]]
        last["output_poses"][-1][11] += .1
        self.windows.append(last)
        report = self.evaluate()
        self.assertAlmostEqual(report["methods"]["initial"]["metrics"]["ate_m"]["rmse"], 0, places=12)
        self.assertAlmostEqual(report["methods"]["estimate"]["terminal_error"]["abs_z_m"], .1)
        self.assertEqual(report["solver"]["outer_iterations"], 2)
        self.assertEqual(report["solver"]["reason"], "cost_stagnation")
        last["begin"] = 0
        with self.assertRaisesRegex(ValueError, "fixed core"):
            self.evaluate()

    def test_cli_outputs_finite_json_and_does_not_overwrite(self):
        output = self.root / "evaluation.json"
        command = [sys.executable, str(TOOL), "--run", str(self.run),
                   "--reference", str(self.reference), "--out", str(output)]
        first = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        content = output.read_text()
        json.dumps(json.loads(content), allow_nan=False)
        second = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("new file", second.stderr)
        self.assertEqual(output.read_text(), content)


if __name__ == "__main__":
    unittest.main()
