"""
Image Panorama & Mosaic Stitching Engine.
Implements:
1. Section 2.1: Feature correspondence & Homography estimation for panoramas.
2. Section 2.2: Bounding box calculation, translation matrix T, and inverse plane warping.
3. Section 2.3: Canvas assembly, overlay, and seamless blending for 2-image mosaics.
4. Section 3 (Bonus): Multi-image (3-image) sequential and center-referenced panorama stitching.
"""

from typing import Optional, Tuple, Dict, Any, List
import cv2
import numpy as np

from src.features import get_correspondences
from src.homography import ransac_homography, apply_homography
from src.warp import get_image_corners, warp_image_inverse


def compute_panorama_canvas_and_homography(
    img_dest: np.ndarray,
    img_src: np.ndarray,
    H_src_to_dest: np.ndarray
) -> Tuple[Tuple[int, int], np.ndarray, Tuple[int, int]]:
    """
    Computes the bounding canvas size, translation matrix T, and modified
    homography required to warp img_src into img_dest's frame without clipping (Section 2.2).

    Args:
        img_dest: Reference image (does not change perspective).
        img_src: Source image to be warped into dest frame.
        H_src_to_dest: 3x3 homography mapping img_src -> img_dest.

    Returns:
        canvas_shape: (canvas_h, canvas_w).
        H_warp: Modified 3x3 homography mapping img_src -> canvas coordinates.
        dest_offset: (offset_x, offset_y) integer coordinates where img_dest is placed on canvas.
    """
    h_dst, w_dst = img_dest.shape[:2]
    h_src, w_src = img_src.shape[:2]

    # Corners of destination image
    corners_dst = get_image_corners(w_dst, h_dst)

    # Corners of source image projected into destination frame
    corners_src = get_image_corners(w_src, h_src)
    corners_src_projected = apply_homography(H_src_to_dest, corners_src)

    # Combine all corners to determine total bounding box
    all_x = np.concatenate([corners_dst[:, 0], corners_src_projected[:, 0]])
    all_y = np.concatenate([corners_dst[:, 1], corners_src_projected[:, 1]])

    min_x = np.min(all_x)
    max_x = np.max(all_x)
    min_y = np.min(all_y)
    max_y = np.max(all_y)

    # Translation offset to ensure non-negative canvas indices
    offset_x = int(np.floor(min(0.0, min_x)))
    offset_y = int(np.floor(min(0.0, min_y)))

    # Shift translation matrix
    T = np.array([
        [1.0, 0.0, -float(offset_x)],
        [0.0, 1.0, -float(offset_y)],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # Modified homography mapping source directly to canvas coordinates
    H_warp = T @ H_src_to_dest

    canvas_w = int(np.ceil(max_x - min(0.0, min_x))) + 1
    canvas_h = int(np.ceil(max_y - min(0.0, min_y))) + 1

    return (canvas_h, canvas_w), H_warp, (-offset_x, -offset_y)


def stitch_two_images(
    img1: np.ndarray,
    img2: np.ndarray,
    ratio_threshold: float = 0.75,
    inlier_threshold: float = 3.0,
    blend_mode: str = 'overlay'
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Stitches two overlapping images into a single panorama mosaic (Section 2.3).
    img1 is kept in its original perspective frame (destination), and img2 is warped into it.

    Args:
        img1: Base / Destination image (e.g. view 1).
        img2: Overlapping / Source image to be warped (e.g. view 2).
        ratio_threshold: Lowe's ratio test threshold.
        inlier_threshold: RANSAC distance threshold in pixels.
        blend_mode: 'overlay' (per Section 2.3 spec) or 'feather' (smooth linear blending).

    Returns:
        mosaic: Stitched panorama canvas.
        H_2to1: Homography matrix mapping img2 -> img1.
        metadata: Dictionary with inlier count, canvas shape, and offsets.
    """
    # 1. Correspondences between img2 (source) and img1 (destination)
    pts2, pts1, kp2, kp1, matches = get_correspondences(
        img2, img1, ratio_threshold=ratio_threshold
    )

    if len(pts2) < 4:
        raise ValueError(f"Insufficient matches found between images: {len(pts2)} < 4.")

    # 2. Robust Homography via RANSAC
    H_2to1, inlier_mask = ransac_homography(
        pts2, pts1, inlier_threshold=inlier_threshold
    )

    # 3. Canvas calculation and translation
    canvas_shape, H_warp, (dest_x, dest_y) = compute_panorama_canvas_and_homography(
        img1, img2, H_2to1
    )

    canvas_h, canvas_w = canvas_shape
    c = img1.shape[2] if img1.ndim == 3 else 1

    # 4. Inverse warp img2 onto the enlarged canvas
    warped_img2, mask_warped2 = warp_image_inverse(img2, H_warp, (canvas_h, canvas_w))

    # 5. Place img1 on the canvas at (dest_x, dest_y)
    h1, w1 = img1.shape[:2]
    canvas = np.zeros((canvas_h, canvas_w, c), dtype=img1.dtype) if img1.ndim == 3 else np.zeros((canvas_h, canvas_w), dtype=img1.dtype)
    mask_img1 = np.zeros((canvas_h, canvas_w), dtype=bool)

    # Paste img1 onto its offset window
    canvas[dest_y:dest_y + h1, dest_x:dest_x + w1] = img1
    mask_img1[dest_y:dest_y + h1, dest_x:dest_x + w1] = True

    # 6. Composite / Blend
    if blend_mode == 'overlay':
        # Handout Sec 2.3: "overlay one view onto the other, simply leaving it black wherever no data is available."
        # Where img1 has no data, fill with warped_img2; where img1 is present, keep img1 (or vice versa)
        overlap = mask_img1 & mask_warped2
        only_img2 = mask_warped2 & (~mask_img1)

        canvas[only_img2] = warped_img2[only_img2]
        # In overlap region, we can average or overlay
        canvas[overlap] = (canvas[overlap].astype(np.float32) * 0.5 +
                          warped_img2[overlap].astype(np.float32) * 0.5).astype(img1.dtype)

    elif blend_mode == 'feather':
        # Smooth distance transform / linear feathering
        dist1 = cv2.distanceTransform(mask_img1.astype(np.uint8), cv2.DIST_L2, 3)
        dist2 = cv2.distanceTransform(mask_warped2.astype(np.uint8), cv2.DIST_L2, 3)
        sum_dist = dist1 + dist2
        sum_dist[sum_dist == 0] = 1.0

        w1_map = (dist1 / sum_dist)[..., np.newaxis] if img1.ndim == 3 else (dist1 / sum_dist)
        w2_map = (dist2 / sum_dist)[..., np.newaxis] if img1.ndim == 3 else (dist2 / sum_dist)

        canvas = (canvas.astype(np.float32) * w1_map +
                  warped_img2.astype(np.float32) * w2_map)
        canvas = np.clip(canvas, 0, 255).astype(img1.dtype)

    metadata = {
        'num_inliers': int(np.sum(inlier_mask)),
        'total_matches': len(pts2),
        'canvas_shape': canvas_shape,
        'dest_offset': (dest_x, dest_y),
        'inlier_ratio': float(np.sum(inlier_mask)) / max(1, len(pts2))
    }

    return canvas, H_2to1, metadata


def stitch_three_images(
    img1: np.ndarray,
    img2: np.ndarray,
    img3: np.ndarray,
    order: str = 'sequential',
    ratio_threshold: float = 0.75,
    inlier_threshold: float = 3.0
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Stitches 3 overlapping images together (Section 3 Bonus).

    Supports two stitching strategies:
    1. 'sequential':
       - Step 1: Stitch img1 and img2 -> mosaic_12.
       - Step 2: Extract correspondences between mosaic_12 and img3, stitch -> final mosaic.
    2. 'center_reference' (Recommended for least projective distortion):
       - Uses central image img2 as base plane.
       - Warps img1 -> img2, and img3 -> img2.

    Returns:
        final_mosaic: Composite stitched 3-image panorama.
        homographies: List of intermediate homography matrices.
    """
    if order == 'sequential':
        # Step 1: Stitch 2 images together
        mosaic_12, H_2to1, _ = stitch_two_images(
            img1, img2, ratio_threshold=ratio_threshold, inlier_threshold=inlier_threshold
        )

        # Step 2: Stitch result with 3rd image
        mosaic_123, H_3to12, _ = stitch_two_images(
            mosaic_12, img3, ratio_threshold=ratio_threshold, inlier_threshold=inlier_threshold
        )

        return mosaic_123, [H_2to1, H_3to12]

    elif order == 'center_reference':
        # Use center image (img2) as the coordinate plane
        # Warp img1 -> img2
        mosaic_left, H_1to2, _ = stitch_two_images(
            img2, img1, ratio_threshold=ratio_threshold, inlier_threshold=inlier_threshold
        )
        # Warp img3 -> mosaic_left
        mosaic_final, H_3to_mid, _ = stitch_two_images(
            mosaic_left, img3, ratio_threshold=ratio_threshold, inlier_threshold=inlier_threshold
        )
        return mosaic_final, [H_1to2, H_3to_mid]
    else:
        raise ValueError(f"Unknown order: {order}. Must be 'sequential' or 'center_reference'.")
