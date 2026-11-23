"""
Automated unit tests for Image Warping, Central Aspect Ratio Cropping,
and Inverse Bilinear Interpolation.
"""

import unittest
import numpy as np
import cv2

from src.warp import (
    crop_ar_frame_central,
    warp_image_inverse,
    get_book_corners_in_frame
)


class TestWarp(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        # Create a synthetic color gradient image (height=120, width=160, channels=3)
        h, w = 120, 160
        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        r = (x * 255.0 / w).astype(np.uint8)
        g = (y * 255.0 / h).astype(np.uint8)
        b = ((x + y) * 255.0 / (w + h)).astype(np.uint8)
        self.test_img = np.stack([b, g, r], axis=-1)

    def test_identity_homography_warp(self):
        """Warping with Identity H should leave the image unchanged inside bounds."""
        H_identity = np.eye(3, dtype=np.float64)
        h, w = self.test_img.shape[:2]

        warped, mask = warp_image_inverse(self.test_img, H_identity, (h, w))

        # Check mask covers entire canvas
        self.assertTrue(np.all(mask))

        # Difference should be 0 or sub-pixel negligible
        diff = np.max(np.abs(warped.astype(np.float64) - self.test_img.astype(np.float64)))
        self.assertLessEqual(diff, 1.0)

    def test_pure_translation_warp(self):
        """Warping with translation H should shift the image accurately."""
        tx, ty = 15.0, 20.0
        H_trans = np.array([
            [1.0, 0.0, tx],
            [0.0, 1.0, ty],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        h, w = self.test_img.shape[:2]
        warped, mask = warp_image_inverse(self.test_img, H_trans, (h, w))

        # Pixel at (x + tx, y + ty) in warped image should equal pixel at (x, y) in source
        x_src, y_src = 40, 50
        x_dst, y_dst = int(x_src + tx), int(y_src + ty)

        src_val = self.test_img[y_src, x_src]
        dst_val = warped[y_dst, x_dst]

        np.testing.assert_allclose(src_val, dst_val, atol=1.0)

    def test_compare_with_opencv_warp_perspective(self):
        """Tests that our custom inverse warp matches cv2.warpPerspective."""
        # Random projective transform
        theta = np.deg2rad(5.0)
        c, s = np.cos(theta), np.sin(theta)
        H = np.array([
            [c * 0.9, -s, 10.0],
            [s,  c * 0.9, 12.0],
            [0.0001, -0.0001, 1.0]
        ], dtype=np.float64)

        h, w = self.test_img.shape[:2]
        out_shape = (h, w)

        custom_warped, custom_mask = warp_image_inverse(self.test_img, H, out_shape)

        cv_warped = cv2.warpPerspective(
            self.test_img, H, (w, h), flags=cv2.INTER_LINEAR
        )

        # In the valid region away from boundaries, custom should match cv2 closely (< 2.0 pixel diff)
        # Avoid boundary 2-pixel margin where cv2 border handling might differ
        valid_interior = custom_mask[2:-2, 2:-2]
        diff = np.abs(
            custom_warped[2:-2, 2:-2][valid_interior].astype(float) -
            cv_warped[2:-2, 2:-2][valid_interior].astype(float)
        )
        self.assertLess(np.mean(diff), 1.0)

    def test_crop_ar_frame_central(self):
        """Tests that center-cropping produces exact aspect ratio without distortion."""
        # 16:9 widescreen frame (1080 x 1920)
        frame_wide = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Target aspect ratio: 3:4 (width / height = 0.75)
        target_ar = 0.75
        cropped = crop_ar_frame_central(frame_wide, target_ar)

        new_h, new_w = cropped.shape[:2]
        result_ar = new_w / float(new_h)

        self.assertAlmostEqual(result_ar, target_ar, places=2)
        self.assertEqual(new_h, 1080)  # Height preserved, width cropped
        self.assertEqual(new_w, 810)

    def test_dark_noisy_frame_letterbox_robustness(self):
        """Tests that dark frames with isolated noise patches do not collapse into tiny thumbnails."""
        dark_noisy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        # Add a tiny noise cluster in the middle
        dark_noisy_frame[180:194, 300:309] = 30

        target_ar = 0.795
        cropped = crop_ar_frame_central(dark_noisy_frame, target_ar)
        h, w = cropped.shape[:2]

        # Should maintain normal dimensions, NOT collapse to 14x9
        self.assertGreater(h, 200)
        self.assertGreater(w, 150)
        self.assertAlmostEqual(w / float(h), target_ar, places=2)


if __name__ == '__main__':
    unittest.main()
