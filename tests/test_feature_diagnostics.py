import unittest
import tempfile
import os

import numpy as np
import torch

from scripts.feature_diagnostics_common import (
    FeatureStatsAccumulator,
    feature_summary,
    gather_correspondence_similarities,
    gradient_magnitude,
    save_histogram,
    summarize_values,
)


class FeatureDiagnosticsTest(unittest.TestCase):
    def test_correspondence_similarity_uses_left_minus_disparity_geometry(self):
        left = torch.zeros(1, 2, 1, 5)
        right = torch.zeros(1, 2, 1, 5)
        left[0, :, 0, 2] = torch.tensor([1.0, 0.0])
        left[0, :, 0, 3] = torch.tensor([0.0, 1.0])
        right[0, :, 0, 1] = torch.tensor([1.0, 0.0])
        right[0, :, 0, 2] = torch.tensor([0.0, 1.0])
        right[0, :, 0, 0] = torch.tensor([-1.0, 0.0])
        right[0, :, 0, 3] = torch.tensor([0.0, -1.0])

        disparity = torch.ones(1, 1, 5)
        valid = torch.zeros(1, 1, 5, dtype=torch.bool)
        valid[0, 0, 2:4] = True
        wrong_offsets = torch.tensor([[[0.0, 0.0, 1.0, -1.0, 0.0]]])

        result = gather_correspondence_similarities(
            left, right, disparity, valid, wrong_offsets
        )

        np.testing.assert_allclose(result["sim_pos"], [1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(result["sim_neg"], [-1.0, -1.0], atol=1e-6)
        np.testing.assert_allclose(result["margin"], [2.0, 2.0], atol=1e-6)

    def test_feature_summary_reports_norm_and_channel_variance(self):
        feature = torch.tensor(
            [[[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]]
        )

        summary = feature_summary(feature)

        self.assertEqual(summary["nan_count"], 0)
        self.assertEqual(summary["inf_count"], 0)
        self.assertAlmostEqual(summary["zero_ratio"], 4 / 6)
        self.assertAlmostEqual(summary["l2_norm"]["mean"], 1.0)
        self.assertEqual(summary["channel_variance_ranking"][0]["channel"], 0)
        self.assertEqual(len(summary["channel_mean"]), 3)

    def test_summarize_values_handles_empty_input(self):
        summary = summarize_values(np.array([], dtype=np.float32))

        self.assertEqual(summary["count"], 0)
        self.assertIsNone(summary["mean"])

    def test_gradient_magnitude_supports_channel_first_feature_map(self):
        feature = np.zeros((2, 3, 4), dtype=np.float32)
        feature[0, :, :2] = 1.0
        feature[1, :, 2:] = 1.0
        np.testing.assert_allclose(np.linalg.norm(feature, axis=0), 1.0)

        gradient = gradient_magnitude(feature)

        self.assertEqual(gradient.shape, (3, 4))
        self.assertGreater(float(gradient.max()), 0.0)

    def test_histogram_uses_headless_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "histogram.png")

            save_histogram(path, {"values": [0.0, 1.0]}, "title", "value")

            self.assertTrue(os.path.exists(path))

    def test_zero_wrong_offset_is_not_counted_as_negative(self):
        feature = torch.ones(1, 2, 1, 1)
        disparity = torch.zeros(1, 1, 1)
        valid = torch.ones(1, 1, 1, dtype=torch.bool)

        result = gather_correspondence_similarities(
            feature, feature, disparity, valid, torch.zeros_like(disparity)
        )

        self.assertEqual(len(result["sim_pos"]), 0)

    def test_streaming_feature_stats_matches_direct_summary_moments(self):
        feature = torch.tensor(
            [[[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]]
        )
        accumulator = FeatureStatsAccumulator()
        accumulator.update(feature)

        summary = accumulator.summary()

        self.assertAlmostEqual(summary["global"]["mean"], float(feature.mean()))
        self.assertAlmostEqual(summary["global"]["std"], float(feature.std(unbiased=False)))
        self.assertAlmostEqual(summary["l2_norm"]["mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
