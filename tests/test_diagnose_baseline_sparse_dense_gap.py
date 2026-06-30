import unittest

import numpy as np

from scripts.diagnose_baseline_sparse_dense_gap import (
    ErrorAccumulator,
    fit_prediction_line,
    summarize_errors,
)


class BaselineSparseDenseGapTest(unittest.TestCase):
    def test_summarize_errors_reports_quantiles_and_bad_rates(self):
        errors = np.array([0.0, 0.5, 1.5, 3.5], dtype=np.float32)

        summary = summarize_errors(errors)

        self.assertEqual(summary["count"], 4)
        self.assertAlmostEqual(summary["mean"], 1.375)
        self.assertAlmostEqual(summary["median"], 1.0)
        self.assertAlmostEqual(summary["bad1"], 0.5)
        self.assertAlmostEqual(summary["bad3"], 0.25)

    def test_fit_prediction_line_recovers_scale_and_offset(self):
        gt = np.array([1.0, 2.0, 3.0, 4.0])
        pred = 2.0 * gt + 1.0

        line = fit_prediction_line(gt, pred)

        self.assertAlmostEqual(line["scale"], 2.0)
        self.assertAlmostEqual(line["offset"], 1.0)
        self.assertGreater(line["corrcoef"], 0.99)

    def test_accumulator_groups_errors_by_name(self):
        accumulator = ErrorAccumulator()
        accumulator.update(
            gt=np.array([1.0, 2.0, 3.0]),
            pred=np.array([1.1, 2.5, 5.0]),
            groups={
                "region": np.array(["top", "top", "bottom"]),
                "scene": np.array(["a", "a", "b"]),
            },
        )

        summary = accumulator.summary()

        self.assertEqual(summary["global"]["count"], 3)
        self.assertEqual(summary["by_region"]["top"]["count"], 2)
        self.assertEqual(summary["by_scene"]["b"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
