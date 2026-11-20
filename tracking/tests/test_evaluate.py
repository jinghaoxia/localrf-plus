"""Synthetic contract tests for independent offline evaluation."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


TOOL = Path(__file__).resolve().parents[1] / "tools" / "evaluate.py"
spec = importlib.util.spec_from_file_location("tracking_offline_evaluate", TOOL)
evaluation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluation
spec.loader.exec_module(evaluation)


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, rows):
        path = self.root / name
        path.write_text("# timestamp tx ty tz qx qy qz qw\n" + "\n".join(rows) + "\n")
        return path

    def trajectory(self, name, indices=range(7), scale=1, offset=0, z=0):
        return self.write(name, [f"{i + 0.093057:.6f} {scale*i+offset} 0 {z} 0 0 0 1" for i in indices])

    def test_no_alignment_no_scale_fit_anchor_exclusion(self):
        reference = self.trajectory("reference.tum")
        initial = self.trajectory("initial.tum")
        estimate = self.trajectory("estimate.tum", scale=2, offset=5, z=3)
        report = evaluation.evaluate(initial, estimate, reference, 7)
        result = report["methods"]["estimate"]
        self.assertAlmostEqual(result["metrics"]["ate_m"]["rmse"],
                               np.sqrt(np.mean((np.arange(1, 7) + 5) ** 2 + 9)))
        self.assertEqual(result["metrics"]["z_m"]["rmse"], 3)
        self.assertEqual(result["path"]["full_prefix_ratio"], 2)
        self.assertEqual(result["metrics"]["ate_m"]["count"], 6)
        self.assertEqual(report["alignment"], "none")
        self.assertFalse(report["scale_fit"])
        json.dumps(report, allow_nan=False)

    def test_missing_rows_preserve_reference_gaps(self):
        reference = self.trajectory("reference.tum")
        initial = self.trajectory("initial.tum")
        estimate = self.trajectory("estimate.tum", indices=[0, 2, 5, 6])
        report = evaluation.evaluate(initial, estimate, reference, 7)
        result = report["methods"]["estimate"]
        self.assertEqual(result["missing_indices"], [1, 3, 4])
        self.assertEqual([(p["first"], p["second"]) for p in result["rpe_by_reference_index_gap"]["1"]["pairs"]], [(5, 6)])
        self.assertEqual([(p["first"], p["second"]) for p in result["rpe_by_reference_index_gap"]["5"]["pairs"]], [(0, 5)])
        self.assertIsNone(result["path"]["full_prefix_ratio"])
        self.assertEqual(result["path"]["consecutive_reference_edges"], 1)
        self.assertEqual(report["common_nonanchor_indices"], [2, 5, 6])

    def test_distance_rpe_uses_actual_arc_and_requires_contiguous_coverage(self):
        ref = self.trajectory("gt.tum", indices=range(30), scale=2)
        est = self.trajectory("est.tum", indices=[i for i in range(30) if i != 14], scale=2.2)
        rpe = evaluation.evaluate(est, est, ref, 30)["methods"]["estimate"]["rpe_by_reference_distance_m"]
        for length, count in [(1, 27), (10, 19), (50, 0)]:
            self.assertEqual(rpe[str(length)]["scored_segments"], count)
            if count:
                self.assertAlmostEqual(rpe[str(length)]["translation_percent"]["mean"], 10)
                self.assertEqual(rpe[str(length)]["rotation_deg_per_m"]["mean"], 0)

    def test_missing_terminal_is_not_substituted(self):
        reference = self.trajectory("reference.tum")
        estimate = self.trajectory("estimate.tum", indices=[0, 1, 2])
        result = evaluation.evaluate(estimate, estimate, reference, 7)["methods"]["estimate"]
        self.assertIsNone(result["terminal_error"])
        self.assertEqual(result["matched_frames"], 3)

    def test_timestamp_uses_decimal_and_strict_one_microsecond(self):
        reference = self.write("reference.tum", [
            "1544189387.246410 0 0 0 0 0 0 1", "1544189387.746410 1 0 0 0 0 0 1"])
        within = self.write("within.tum", [
            "1544189387.246411 0 0 0 0 0 0 1", "1544189387.746410 1 0 0 0 0 0 1"])
        outside = self.write("outside.tum", [
            "1544189387.2464111 0 0 0 0 0 0 1", "1544189387.746410 1 0 0 0 0 0 1"])
        ref = evaluation.read_tum(reference)
        self.assertEqual(len(evaluation.associate(evaluation.read_tum(within), ref, 2)), 2)
        self.assertEqual(evaluation.associate(evaluation.read_tum(outside), ref, 2), {1: 1})

    def test_ambiguous_or_duplicate_time_rejected(self):
        reference = self.write("reference.tum", ["0.000000 0 0 0 0 0 0 1", "0.000002 0 0 0 0 0 0 1"])
        estimate = self.write("estimate.tum", ["0.000001 0 0 0 0 0 0 1"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            evaluation.associate(evaluation.read_tum(estimate), evaluation.read_tum(reference), 2)
        for name, rows in (("duplicate.tum", ["0 0 0 0 0 0 0 1"] * 2),
                           ("reversed.tum", ["1 0 0 0 0 0 0 1", "0 0 0 0 0 0 0 1"])):
            with self.assertRaises(ValueError):
                evaluation.read_tum(self.write(name, rows))

    def test_tilt_ignores_world_heading_and_detects_inclination(self):
        reference = Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix()
        heading = Rotation.from_euler("z", 70, degrees=True).as_matrix()
        self.assertAlmostEqual(evaluation.tilt_error_deg(heading @ reference, reference), 0, places=12)
        self.assertAlmostEqual(evaluation.rotation_error_deg(heading @ reference, reference), 70, places=10)
        tilted = Rotation.from_euler("x", 12, degrees=True).as_matrix()
        self.assertAlmostEqual(evaluation.tilt_error_deg(tilted, np.eye(3)), 12, places=10)

    def test_relative_tilt_uses_original_world_axis(self):
        start = Rotation.from_euler("xyz", [35, 20, 10], degrees=True).as_matrix()
        world_yaw = Rotation.from_euler("z", 30, degrees=True).as_matrix()
        def row(time, rotation):
            quaternion = Rotation.from_matrix(rotation).as_quat()
            return f"{time} 0 0 0 " + " ".join(str(value) for value in quaternion)
        reference = self.write("reference.tum", [row(0, start), row(1, start)])
        estimate = self.write("estimate.tum", [row(0, start), row(1, world_yaw @ start)])
        result = evaluation.evaluate(estimate, estimate, reference, 2)["methods"]["estimate"]
        relative = result["rpe_by_reference_index_gap"]["1"]
        self.assertAlmostEqual(relative["rotation_deg"]["rmse"], 30, places=10)
        self.assertAlmostEqual(relative["tilt_deg"]["rmse"], 0, places=10)

    def test_invalid_values_and_empty_estimate(self):
        for row in ("0 nan 0 0 0 0 0 1", "0 0 0 0 0 0 0 0", "nan 0 0 0 0 0 0 1"):
            with self.assertRaises(ValueError):
                evaluation.read_tum(self.write("invalid.tum", [row]))
        reference = self.trajectory("reference.tum")
        empty = self.write("empty.tum", [])
        report = evaluation.evaluate(empty, empty, reference, 7)
        result = report["methods"]["estimate"]
        self.assertEqual(result["status"], "no_nonanchor_samples")
        self.assertEqual(result["matched_frames"], 0)
        self.assertIsNone(result["metrics"]["ate_m"]["rmse"])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
