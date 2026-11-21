"""
Automated unit tests for Panorama stitching and canvas calculation.
"""

import unittest
import numpy as np
import cv2

from src.panorama import (
    compute_panorama_canvas_and_homography,
    stitch_two_images,
    stitch_three_images
)


class TestPanorama(unittest.TestCase):

    def setUp(self):
        # Create a synthetic high-texture scene (checkerboard + circles + text)
        canvas_h, canvas_w = 400, 800
        scene = np.full((canvas_h, canvas_w, 3), 240, dtype=np.uint8)

        # Draw grid, shapes, and text to ensure abundant SIFT keypoints
        for y in range(0, canvas_h, 40):
            cv2.line(scene, (0, y), (canvas_w, y), (100, 100, 100), 2)
        for x in range(0, canvas_w, 40):
            cv2.line(scene, (x, 0), (x, canvas_h), (100, 100, 100), 2)

        for i in range(10, 750, 60):
            cv2.circle(scene, (i, 200), 25, ((i * 3) % 255, (i * 7) % 255, 150), -1)
            cv2.putText(scene, f"FEATURE_{i}", (i - 20, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        # View 1: Left window [0, 450]
        self.view1 = scene[:, 0:450].copy()

        # View 2: Overlapping Right window [300, 750] (150px overlap)
        self.view2 = scene[:, 300:750].copy()

        # View 3: Further Right window [600, 800]
        self.view3 = scene[:, 600:800].copy()

    def test_canvas_computation_positive_translation(self):
        """Tests that rightwards translation expands canvas correctly."""
        H_trans = np.array([
            [1.0, 0.0, 300.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        canvas_shape, H_warp, (dest_x, dest_y) = compute_panorama_canvas_and_homography(
            self.view1, self.view2, H_trans
        )

        self.assertEqual(dest_x, 0)
        self.assertEqual(dest_y, 0)
        self.assertGreaterEqual(canvas_shape[1], 700)

    def test_stitch_two_images_pipeline(self):
        """Tests that two overlapping textured views are matched and stitched."""
        stitched, H, meta = stitch_two_images(
            self.view1, self.view2, ratio_threshold=0.8, inlier_threshold=3.0
        )

        self.assertGreater(meta['num_inliers'], 15)
        self.assertGreater(stitched.shape[1], self.view1.shape[1])
        self.assertGreater(stitched.shape[0], 0)

    def test_stitch_three_images_pipeline(self):
        """Tests sequential stitching of three overlapping views (Section 3 Bonus)."""
        stitched, homographies = stitch_three_images(
            self.view1, self.view2, self.view3, order='sequential', ratio_threshold=0.8
        )

        self.assertEqual(len(homographies), 2)
        self.assertGreater(stitched.shape[1], self.view1.shape[1])


if __name__ == '__main__':
    unittest.main()
