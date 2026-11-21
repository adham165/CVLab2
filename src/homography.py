"""
Planar Homography module.
Implements:
1. Analytical computation of 3x3 homography matrix H via linear system Ax = b (with H3,3 = 1)
   as strictly defined in Section 1.2 of the assignment handout.
2. Homogeneous/non-homogeneous point mapping and reprojection error computation.
3. Robust RANSAC homography estimation for outlier rejection.
"""

from typing import Optional, Tuple
import numpy as np


def compute_homography(pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """
    Computes the 3x3 homography matrix H such that p' ~ H * p,
    mapping points from pts1 to pts2.

    Implements the linear system Ax = b specified in Section 1.2:
    - 8 unknowns of H are stacked into 8-vector x: [h11, h12, h13, h21, h22, h23, h31, h32]^T
    - b is a 2n-vector containing image points [x'1, y'1, ..., x'n, y'n]^T
    - A is a (2n x 8) matrix
    - H3,3 is fixed to 1.0

    Args:
        pts1: (N, 2) array of 2D coordinates in source image (x, y).
        pts2: (N, 2) array of 2D coordinates in destination image (x', y').

    Returns:
        H: (3, 3) homography matrix with H[2, 2] = 1.0.

    Raises:
        ValueError: If fewer than 4 point pairs are provided.
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)

    n = pts1.shape[0]
    if n < 4:
        raise ValueError(f"At least 4 point correspondences required, got {n}.")

    A = np.zeros((2 * n, 8), dtype=np.float64)
    b = np.zeros((2 * n,), dtype=np.float64)

    for i in range(n):
        x, y = pts1[i, 0], pts1[i, 1]
        xp, yp = pts2[i, 0], pts2[i, 1]

        # Row 2*i: equation for x'
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * xp, -y * xp]
        b[2 * i] = xp

        # Row 2*i + 1: equation for y'
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * yp, -y * yp]
        b[2 * i + 1] = yp

    # Solve the linear system Ax = b via least-squares
    x_sol, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

    H = np.array([
        [x_sol[0], x_sol[1], x_sol[2]],
        [x_sol[3], x_sol[4], x_sol[5]],
        [x_sol[6], x_sol[7], 1.0]
    ], dtype=np.float64)

    return H


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Transforms 2D points using homography matrix H.
    Handles conversion to homogeneous coordinates and perspective division.

    Args:
        H: (3, 3) homography matrix.
        pts: (N, 2) array of points (x, y).

    Returns:
        pts_mapped: (N, 2) array of transformed points (x', y').
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)

    n = pts.shape[0]
    # Convert to homogeneous coordinates (N, 3)
    pts_homo = np.hstack([pts, np.ones((n, 1), dtype=np.float64)])

    # Matrix multiplication: p' = H * p
    mapped_homo = (H @ pts_homo.T).T  # Shape (N, 3)

    # Perspective division by z-coordinate with numerical epsilon guard
    z = mapped_homo[:, 2:3]
    z_safe = np.where(np.abs(z) < 1e-12, 1e-12 * np.sign(z + 1e-15), z)
    pts_mapped = mapped_homo[:, :2] / z_safe

    return pts_mapped


def compute_reprojection_error(
    H: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray
) -> np.ndarray:
    """
    Computes Euclidean reprojection error for each point pair:
    error_i = || p'_i - apply_homography(H, p_i) ||_2

    Args:
        H: (3, 3) homography matrix.
        pts1: (N, 2) points in image 1.
        pts2: (N, 2) corresponding points in image 2.

    Returns:
        errors: (N,) array of Euclidean distances in pixels.
    """
    pts2_pred = apply_homography(H, pts1)
    errors = np.linalg.norm(pts2 - pts2_pred, axis=1)
    return errors


def ransac_homography(
    pts1: np.ndarray,
    pts2: np.ndarray,
    num_iters: int = 2500,
    inlier_threshold: float = 3.0,
    min_inliers: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimates homography robustly using RANSAC to eliminate outliers.

    Args:
        pts1: (N, 2) array of points in image 1.
        pts2: (N, 2) array of points in image 2.
        num_iters: Number of RANSAC sampling iterations.
        inlier_threshold: Max reprojection distance (in pixels) to consider an inlier.
        min_inliers: Minimum number of inliers required to accept model.

    Returns:
        best_H: (3, 3) optimal homography refitted on all consensus inliers.
        inlier_mask: (N,) boolean array indicating inlier status for each point.
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    n = pts1.shape[0]

    if n < 4:
        raise ValueError(f"At least 4 correspondences required for RANSAC, got {n}.")

    best_H = None
    best_inlier_mask = np.zeros(n, dtype=bool)
    max_inliers = 0

    rng = np.random.default_rng(42)

    for _ in range(num_iters):
        # Sample 4 non-collinear random points
        sample_indices = rng.choice(n, size=4, replace=False)
        p1_sample = pts1[sample_indices]
        p2_sample = pts2[sample_indices]

        try:
            H_cand = compute_homography(p1_sample, p2_sample)
            if np.any(np.isnan(H_cand)) or np.any(np.isinf(H_cand)):
                continue

            errors = compute_reprojection_error(H_cand, pts1, pts2)
            inlier_mask = errors < inlier_threshold
            num_inliers = int(np.sum(inlier_mask))

            if num_inliers > max_inliers:
                max_inliers = num_inliers
                best_inlier_mask = inlier_mask
                best_H = H_cand

                # Early stopping if overwhelmingly high inlier ratio
                if max_inliers > 0.95 * n:
                    break

        except (np.linalg.LinAlgError, ValueError):
            continue

    if best_H is None or max_inliers < min_inliers:
        # Fallback to direct least squares if RANSAC failed to find consensus
        best_H = compute_homography(pts1, pts2)
        best_inlier_mask = np.ones(n, dtype=bool)
    else:
        # Refit on all discovered inliers for maximum numerical precision
        inlier_pts1 = pts1[best_inlier_mask]
        inlier_pts2 = pts2[best_inlier_mask]
        best_H = compute_homography(inlier_pts1, inlier_pts2)

    return best_H, best_inlier_mask
