import unittest

import torch

from utils.stereo_geometry import build_stereo_valid_mask, stereo_mask_stats


class StereoGeometryTest(unittest.TestCase):
    def test_filters_right_out_of_bounds_2d(self):
        disp = torch.tensor([
            [2.0, 0.0, 1.0, 5.0],
            [float("nan"), float("inf"), -1.0, 3.0],
        ])
        base = torch.ones_like(disp, dtype=torch.bool)

        mask = build_stereo_valid_mask(disp, base, width=4, max_disp=4)

        expected = torch.tensor([
            [False, True, True, False],
            [False, False, False, True],
        ])
        self.assertTrue(torch.equal(mask, expected))

    def test_filters_batched_masks(self):
        disp = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 1.0, 0.0]]])
        base = torch.ones_like(disp, dtype=torch.bool)

        mask = build_stereo_valid_mask(disp, base, width=3)

        expected = torch.tensor([[[True, True, True], [False, True, True]]])
        self.assertTrue(torch.equal(mask, expected))

    def test_scale_converts_disparity_to_grid_coordinates(self):
        # On a 1/4 grid, full-res disparity 8 px shifts by 2 feature cells.
        disp = torch.tensor([[8.0, 8.0, 8.0, 8.0]])
        base = torch.ones_like(disp, dtype=torch.bool)

        mask = build_stereo_valid_mask(disp, base, width=4, scale=4)

        expected = torch.tensor([[False, False, True, True]])
        self.assertTrue(torch.equal(mask, expected))

    def test_stats_reports_removed_pixels(self):
        before = torch.tensor([[True, True, False]])
        after = torch.tensor([[True, False, False]])

        stats = stereo_mask_stats(before, after)

        self.assertEqual(stats["valid_before"], 2)
        self.assertEqual(stats["valid_after"], 1)
        self.assertEqual(stats["removed"], 1)
        self.assertAlmostEqual(stats["removed_ratio_of_before"], 0.5)


if __name__ == "__main__":
    unittest.main()
