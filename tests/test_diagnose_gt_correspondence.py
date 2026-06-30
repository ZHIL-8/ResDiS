import unittest

import numpy as np

from scripts.diagnose_gt_correspondence import (
    crop_sample,
    geometry_stats,
    timestamp_pair_audit,
)


class DiagnoseGTCorrespondenceTest(unittest.TestCase):
    def test_geometry_stats_counts_right_image_out_of_bounds(self):
        disp = np.array([
            [2.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float32)
        valid = np.array([
            [True, False, True, True],
            [False, False, False, False],
        ])

        stats = geometry_stats(disp, valid)

        self.assertEqual(stats["valid_points"], 3)
        self.assertEqual(stats["right_oob_points"], 1)
        self.assertAlmostEqual(stats["right_oob_ratio"], 1.0 / 3.0)
        self.assertAlmostEqual(stats["disp_max"], 2.0)

    def test_crop_sample_uses_one_window_for_all_arrays(self):
        left = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        right = np.arange(4 * 5, dtype=np.uint8).reshape(4, 5)
        disp = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
        valid = (disp % 2) == 0

        cropped = crop_sample(
            left, right, disp, valid, disp + 100, ~valid,
            top=1, left=2, crop_height=2, crop_width=2,
        )

        np.testing.assert_array_equal(cropped["left_rgb"], left[1:3, 2:4])
        np.testing.assert_array_equal(cropped["right_nir"], right[1:3, 2:4])
        np.testing.assert_array_equal(cropped["disp_filtered"], disp[1:3, 2:4])
        np.testing.assert_array_equal(cropped["valid_filtered"], valid[1:3, 2:4])

    def test_timestamp_pair_audit_reports_nearest_pair_difference(self):
        left_ts = np.array([0, 100, 200], dtype=np.int64)
        right_ts = np.array([10, 110, 310], dtype=np.int64)

        audit = timestamp_pair_audit(left_ts, right_ts, frame_id=2)

        self.assertEqual(audit["index_pair_right_frame_id"], 2)
        self.assertEqual(audit["nearest_right_frame_id"], 1)
        self.assertFalse(audit["index_matches_nearest"])


if __name__ == "__main__":
    unittest.main()
