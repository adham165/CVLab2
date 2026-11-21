"""
Automated unit tests for Homography computation and RANSAC.
Tests:
1. Synthetic ground-truth recovery (exact 4-point solution).
2. Overdetermined system (N=50) with clean and noisy data.
3. Cross-validation against OpenCV cv2.findHomography.
4. RANSAC robustness in the presence of 30% outliers.
"""

import unittest
import numpy as np
import cv2

from src.homography import (
    compute_homography,
    apply_homography,
    compute_reprojection_error,
    ransac_homography
)


class TestHomography(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        # Ground truth homography with rotation, scaling, translation, and perspective
        theta = np.deg2rad(15.0)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        scale = 1.2
        tx, ty = 45.0, -30.0
        p1, p2 = 0.0003, -0.0002

        H_true = np.array([
            [scale * cos_t, -scale * sin_t, tx],
            [scale * sin_t,  scale * cos_t, ty],
            [p1,            p2,            1.0]
        ], dtype=np.float64)

        # Normalize so H[2, 2] == 1.0
        self.H_true = H_true / H_true[2, 2]

    def test_minimal_four_point_exact_recovery(self):
        """Tests that compute_homography solves Ax=b exactly for 4 non-collinear points."""
        pts1 = np.array([
            [10.0, 20.0],
            [180.0, 30.0],
            [190.0, 240.0],
            [15.0, 220.0]
        ], dtype=np.float64)

        pts2 = apply_homography(self.H_true, pts1)

        H_est = compute_homography(pts1, pts2)

        # Strict assertion: numerical error must be below 1e-8
        np.testing.assert_allclose(H_est, self.H_true, atol=1e-8)

        # Reprojection error should be zero
        errors = compute_reprojection_error(H_est, pts1, pts2)
        self.assertLess(np.max(errors), 1e-7)

    def test_overdetermined_system(self):
        """Tests least squares Ax=b with N=50 points."""
        pts1 = np.random.uniform(50.0, 500.0, size=(50, 2))
        pts2 = apply_homography(self.H_true, pts1)

        H_est = compute_homography(pts1, pts2)
        np.testing.assert_allclose(H_est, self.H_true, atol=1e-8)

    def test_compare_with_opencv_find_homography(self):
        """Tests that our custom Ax=b solver agrees with OpenCV cv2.findHomography."""
        pts1 = np.random.uniform(20.0, 400.0, size=(20, 2)).astype(np.float32)
        pts2 = apply_homography(self.H_true, pts1).astype(np.float32)

        H_custom = compute_homography(pts1, pts2)
        H_cv, _ = cv2.findHomography(pts1, pts2, 0)
        # Normalize OpenCV result so H[2, 2] == 1.0
        H_cv_norm = H_cv / H_cv[2, 2]

        np.testing.assert_allclose(H_custom, H_cv_norm, atol=1e-4)

    def test_ransac_with_severe_outliers(self):
        """Tests that RANSAC filters out heavy outliers and recovers the true H."""
        n_inliers = 70
        n_outliers = 30
        n_total = n_inliers + n_outliers

        inliers1 = np.random.uniform(50.0, 500.0, size=(n_inliers, 2))
        inliers2 = apply_homography(self.H_true, inliers1)

        # Add Gaussian noise to inliers
        inliers2 += np.random.normal(0, 0.2, size=inliers2.shape)

        # Corrupt 30 points with wild random outliers
        outliers1 = np.random.uniform(50.0, 500.0, size=(n_outliers, 2))
        outliers2 = np.random.uniform(0.0, 1000.0, size=(n_outliers, 2))

        pts1 = np.vstack([inliers1, outliers1])
        pts2 = np.vstack([inliers2, outliers2])

        # Raw least-squares should fail or have high error
        H_raw = compute_homography(pts1, pts2)
        raw_error = np.mean(compute_reprojection_error(H_raw, inliers1, inliers2))

        # RANSAC should succeed
        H_ransac, inlier_mask = ransac_homography(pts1, pts2, num_iters=1000, inlier_threshold=2.0)
        ransac_error = np.mean(compute_reprojection_error(H_ransac, inliers1, inliers2))

        # RANSAC must significantly outperform raw least-squares
        self.assertLess(ransac_error, 0.8)
        self.assertGreater(raw_error, 10.0)
        self.assertGreaterEqual(np.sum(inlier_mask[:n_inliers]), 65)  # Recovered almost all inliers


if __name__ == '__main__':
    unittest.main()
