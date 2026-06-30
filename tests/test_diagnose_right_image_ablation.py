import unittest

import numpy as np

from scripts.diagnose_right_image_ablation import (
    AblationAccumulator,
    make_derangement,
)


class DiagnoseRightImageAblationTest(unittest.TestCase):
    def test_accumulator_reports_valid_pixel_metrics_and_normal_difference(self):
        accumulator = AblationAccumulator()
        pred = np.array([[[1.0, 4.0], [8.0, 9.0]]], dtype=np.float32)
        gt = np.array([[[1.0, 2.0], [5.0, 100.0]]], dtype=np.float32)
        valid = np.array([[[True, True], [True, False]]])
        normal = np.array([[[1.0, 3.0], [6.0, 9.0]]], dtype=np.float32)

        accumulator.update(pred, gt, valid, normal)
        summary = accumulator.summary()

        self.assertEqual(summary["valid_pixels"], 3)
        self.assertAlmostEqual(summary["epe_filtered"], 5 / 3)
        self.assertAlmostEqual(summary["error_median"], 2.0)
        self.assertAlmostEqual(summary["bad1"], 2 / 3)
        self.assertAlmostEqual(summary["bad2"], 1 / 3)
        self.assertAlmostEqual(summary["bad3"], 0.0)
        self.assertAlmostEqual(summary["d0_vs_normal_mean_abs"], 0.75)

    def test_make_derangement_has_no_fixed_points(self):
        mapping = make_derangement(5, seed=42)

        self.assertEqual(sorted(mapping), list(range(5)))
        self.assertTrue(all(source != target for source, target in enumerate(mapping)))
        self.assertIsNone(make_derangement(1, seed=42))


if __name__ == "__main__":
    unittest.main()
