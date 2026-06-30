import unittest

import numpy as np
import torch

from scripts.diagnose_cost_volume_peakiness import (
    gather_peakiness_metrics,
    judgment,
    summarize_peakiness,
)


class CostVolumePeakinessTest(unittest.TestCase):
    def test_gather_peakiness_metrics_reports_sharp_correct_peak(self):
        prob = torch.zeros(1, 4, 1, 4)
        prob[0, :, 0, 3] = torch.tensor([0.05, 0.10, 0.80, 0.05])
        disp_low = (prob * torch.arange(4).view(1, 4, 1, 1)).sum(dim=1)
        gt = torch.zeros(1, 1, 4)
        gt[0, 0, 3] = 2.0
        valid = torch.zeros(1, 1, 4, dtype=torch.bool)
        valid[0, 0, 3] = True
        gwc = torch.zeros(1, 2, 4, 1, 4)
        gwc[0, 0, :, 0, 3] = torch.tensor([0.0, 0.1, 0.9, 0.2])
        gwc[0, 1, :, 0, 3] = torch.tensor([0.0, 0.2, 0.8, 0.1])

        metrics = gather_peakiness_metrics(prob, disp_low, gt, valid, gwc)

        self.assertAlmostEqual(float(metrics["prob_at_gt"][0]), 0.8, places=6)
        self.assertAlmostEqual(float(metrics["prob_mass_gt_pm1"][0]), 0.95, places=6)
        self.assertEqual(int(metrics["argmax_disparity"][0]), 2)
        self.assertAlmostEqual(float(metrics["argmax_error"][0]), 0.0)
        self.assertAlmostEqual(float(metrics["gwc_argmax_error"][0]), 0.0)
        self.assertTrue(bool(metrics["gt_is_local_prob_peak"][0]))

    def test_raw_gwc_argmax_ignores_geometrically_invalid_zero_entries(self):
        prob = torch.zeros(1, 4, 1, 4)
        prob[0, :, 0, 1] = torch.tensor([0.1, 0.7, 0.1, 0.1])
        disp_low = (prob * torch.arange(4).view(1, 4, 1, 1)).sum(dim=1)
        gt = torch.zeros(1, 1, 4)
        gt[0, 0, 1] = 1.0
        valid = torch.zeros(1, 1, 4, dtype=torch.bool)
        valid[0, 0, 1] = True
        gwc = torch.zeros(1, 1, 4, 1, 4)
        gwc[0, 0, 0, 0, 1] = -0.4
        gwc[0, 0, 1, 0, 1] = -0.2

        metrics = gather_peakiness_metrics(prob, disp_low, gt, valid, gwc)

        self.assertEqual(float(metrics["gwc_argmax_disparity"][0]), 1.0)
        self.assertAlmostEqual(float(metrics["prob_invalid_mass"][0]), 0.2)

    def test_summarize_peakiness_reports_accuracy_rates(self):
        metrics = {
            "prob_max": np.array([0.8, 0.2]),
            "prob_entropy": np.array([0.2, 1.2]),
            "top1_prob": np.array([0.8, 0.2]),
            "top2_prob": np.array([0.1, 0.19]),
            "top1_top2_margin": np.array([0.7, 0.01]),
            "prob_at_gt": np.array([0.8, 0.1]),
            "prob_mass_gt_pm1": np.array([0.95, 0.3]),
            "gt_is_local_prob_peak": np.array([True, False]),
            "argmax_error": np.array([0.0, 3.0]),
            "softargmin_error": np.array([0.2, 2.0]),
            "gwc_argmax_error": np.array([0.0, 4.0]),
        }

        summary = summarize_peakiness(metrics)

        self.assertAlmostEqual(summary["argmax_within_1px_ratio"], 0.5)
        self.assertAlmostEqual(summary["softargmin_within_1px_ratio"], 0.5)
        self.assertAlmostEqual(summary["gt_local_peak_ratio"], 0.5)

    def test_judgment_distinguishes_aggregation_from_raw_gwc(self):
        summary = {
            "valid_points": 100,
            "argmax_within_1px_ratio": 0.95,
            "softargmin_within_1px_ratio": 1.0,
            "gt_local_peak_ratio": 0.75,
            "gwc_argmax_within_1px_ratio": 0.06,
            "gwc_group_argmax_within1_ratio": {"mean": 0.08},
        }

        self.assertEqual(
            judgment(summary),
            "AGGREGATION_RECOVERS_GOOD_SPARSE_GT_PEAKS_FROM_WEAK_RAW_GWC",
        )


if __name__ == "__main__":
    unittest.main()
