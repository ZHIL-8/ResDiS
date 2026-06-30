import unittest

import numpy as np

from scripts.diagnose_sparse_supervision import (
    mask_spatial_stats,
    summarize_ratios,
)


class DiagnoseSparseSupervisionTest(unittest.TestCase):
    def test_summarize_ratios_reports_requested_percentiles(self):
        stats = summarize_ratios([0.1, 0.2, 0.3, 0.4, 0.5])

        self.assertAlmostEqual(stats["mean"], 0.3)
        self.assertAlmostEqual(stats["median"], 0.3)
        self.assertAlmostEqual(stats["p10"], 0.14)
        self.assertAlmostEqual(stats["p90"], 0.46)

    def test_mask_spatial_stats_separates_vertical_bands_and_edges(self):
        mask = np.zeros((6, 4), dtype=bool)
        mask[0:2, 0] = True
        mask[4:6, :] = True
        edges = np.zeros_like(mask)
        edges[:, 0] = True

        stats = mask_spatial_stats(mask, edges)

        self.assertAlmostEqual(stats["upper_ratio"], 2 / 8)
        self.assertAlmostEqual(stats["middle_ratio"], 0.0)
        self.assertAlmostEqual(stats["lower_ratio"], 1.0)
        self.assertAlmostEqual(stats["edge_pixel_supervised_ratio"], 4 / 6)
        self.assertAlmostEqual(stats["valid_points_on_edges_ratio"], 4 / 10)


if __name__ == "__main__":
    unittest.main()
