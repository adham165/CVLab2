"""
Image Warping, Interpolation, and Geometric Transformation module.
Implements:
1. Corner coordinate projection and bounding box calculation (Section 1.3).
2. Aspect-ratio matching central cropping for AR frames (Section 1.4).
3. From-scratch Inverse Warping with Bilinear Interpolation (Section 2.2).
4. Frame overlay and compositing for AR application (Section 1.5).
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from src.homography import apply_homography


def get_image_corners(width: int, height: int) -> np.ndarray:
    """
    Returns the four 2D corner coordinates of an image of size (width, height)
    in clockwise order: top-left, top-right, bottom-right, bottom-left.
    """
    return np.array([
        [0.0, 0.0],
        [float(width - 1), 0.0],
        [float(width - 1), float(height - 1)],
        [0.0, float(height - 1)]
    ], dtype=np.float64)


def get_book_corners_in_frame(
    book_template: np.ndarray,
    H: np.ndarray
) -> np.ndarray:
    """
    Calculates the 4 corners of the book in the video frame by projecting
    the book template corners using homography H (Section 1.3).

    Args:
        book_template: Book template image array (H, W, C) or shape tuple.
        H: Homography matrix mapping book template -> video frame.

    Returns:
        corners_in_frame: (4, 2) array of projected corner coordinates.
    """
    if isinstance(book_template, tuple):
        h, w = book_template[:2]
    else:
        h, w = book_template.shape[:2]

    template_corners = get_image_corners(w, h)
    return apply_homography(H, template_corners)


def detect_letterbox_bbox(
    frame: np.ndarray,
    black_threshold: int = 15,
    min_content_ratio: float = 0.5
) -> Optional[Tuple[int, int, int, int]]:
    """
    Detects stable (y_min, y_max, x_min, x_max) bounding box for active video content.
    Returns None if the frame is dark or has no clear letterbox.
    """
    h_orig, w_orig = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    row_max = np.max(gray, axis=1)
    col_max = np.max(gray, axis=0)

    valid_rows = np.where(row_max > black_threshold)[0]
    valid_cols = np.where(col_max > black_threshold)[0]

    if len(valid_rows) == 0 or len(valid_cols) == 0:
        return None

    y_min, y_max = int(valid_rows[0]), int(valid_rows[-1] + 1)
    x_min, x_max = int(valid_cols[0]), int(valid_cols[-1] + 1)

    if (y_max - y_min) < min_content_ratio * h_orig or (x_max - x_min) < min_content_ratio * w_orig:
        return None

    return (y_min, y_max, x_min, x_max)


def remove_letterbox_borders(
    frame: np.ndarray,
    black_threshold: int = 15,
    min_content_ratio: float = 0.5
) -> np.ndarray:
    """
    Automatically detects and trims cinematic letterbox black bars
    from the top/bottom or left/right borders of video frames.
    Safely rejects dark/black frames to avoid trimming down to compression noise.

    Args:
        frame: Input video frame (H, W, C) or (H, W).
        black_threshold: Pixel intensity threshold below which a row/col is considered black.
        min_content_ratio: Minimum fraction of dimension required to consider active content valid.

    Returns:
        cropped: Frame with letterbox padding removed.
    """
    bbox = detect_letterbox_bbox(frame, black_threshold=black_threshold, min_content_ratio=min_content_ratio)
    if bbox is None:
        return frame

    y_min, y_max, x_min, x_max = bbox
    return frame[y_min:y_max, x_min:x_max]


def crop_ar_frame_central(
    frame: np.ndarray,
    target_aspect_ratio: float,
    strip_letterbox: bool = True,
    letterbox_bbox: Optional[Tuple[int, int, int, int]] = None
) -> np.ndarray:
    """
    Center-crops the AR movie frame to match the target aspect ratio
    (width / height) of the book cover (Section 1.4).

    Args:
        frame: Input AR video frame (H, W, C).
        target_aspect_ratio: Desired (target_width / target_height).
        strip_letterbox: If True, first removes black letterbox padding so active content
                         fills the entire book plane.
        letterbox_bbox: Optional precomputed (y_min, y_max, x_min, x_max) bounding box
                        for consistent letterbox trimming across all frames of a video.

    Returns:
        cropped_frame: Centrally cropped frame matching target aspect ratio.
    """
    if strip_letterbox:
        if letterbox_bbox is not None:
            y_min, y_max, x_min, x_max = letterbox_bbox
            frame = frame[y_min:y_max, x_min:x_max]
        else:
            frame = remove_letterbox_borders(frame)

    h, w = frame.shape[:2]
    current_ar = w / float(h)

    if np.isclose(current_ar, target_aspect_ratio, atol=1e-3):
        return frame.copy()

    if current_ar > target_aspect_ratio:
        # Frame is wider than target -> crop horizontally (left & right)
        new_w = int(round(h * target_aspect_ratio))
        start_x = max(0, (w - new_w) // 2)
        end_x = start_x + new_w
        return frame[:, start_x:end_x].copy()
    else:
        # Frame is taller than target -> crop vertically (top & bottom)
        new_h = int(round(w / target_aspect_ratio))
        start_y = max(0, (h - new_h) // 2)
        end_y = start_y + new_h
        return frame[start_y:end_y, :].copy()


def bilinear_interpolate_vectorized(
    img: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized sub-pixel bilinear interpolation for single or multi-channel images.
    Warp each channel separately or together across the coordinate grid (Section 2.2).

    Args:
        img: Input image (H, W) or (H, W, C).
        x_coords: 1D or 2D array of horizontal source coordinates.
        y_coords: 1D or 2D array of vertical source coordinates.

    Returns:
        sampled: Interpolated values with shape matching coords and channels.
        valid_mask: Boolean mask indicating which coordinates fall strictly within bounds.
    """
    h, w = img.shape[:2]

    # Mask valid coordinates within image bounds
    valid_mask = (x_coords >= 0.0) & (x_coords <= float(w - 1)) & \
                 (y_coords >= 0.0) & (y_coords <= float(h - 1))

    # Clamp coordinates for safe indexing
    x_clamped = np.clip(x_coords, 0.0, float(w - 1))
    y_clamped = np.clip(y_coords, 0.0, float(h - 1))

    x0 = np.floor(x_clamped).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.floor(y_clamped).astype(np.int32)
    y1 = np.clip(y0 + 1, 0, h - 1)

    alpha = (x_clamped - x0).astype(np.float64)
    beta = (y_clamped - y0).astype(np.float64)

    is_color = (img.ndim == 3)
    c = img.shape[2] if is_color else 1

    if is_color:
        alpha = alpha[..., np.newaxis]
        beta = beta[..., np.newaxis]
        out_shape = x_coords.shape + (c,)
    else:
        out_shape = x_coords.shape

    # 4-neighbor sample
    Ia = img[y0, x0].astype(np.float64)
    Ib = img[y0, x1].astype(np.float64)
    Ic = img[y1, x0].astype(np.float64)
    Id = img[y1, x1].astype(np.float64)

    # Bilinear formula:
    # (1 - alpha)*(1 - beta)*Ia + alpha*(1 - beta)*Ib + (1 - alpha)*beta*Ic + alpha*beta*Id
    interpolated = (
        (1.0 - alpha) * (1.0 - beta) * Ia +
        alpha * (1.0 - beta) * Ib +
        (1.0 - alpha) * beta * Ic +
        alpha * beta * Id
    )

    # Zero out out-of-bound pixels
    if is_color:
        interpolated[~valid_mask] = 0.0
    else:
        interpolated[~valid_mask] = 0.0

    return np.clip(interpolated, 0, 255).astype(img.dtype), valid_mask


def warp_image_inverse(
    src_img: np.ndarray,
    H: np.ndarray,
    output_shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Warps src_img using homography H mapping src -> dst via inverse warping:
    For every pixel in destination canvas (output_shape = (H_dst, W_dst)),
    computes (xs, ys) = H^{-1} * (xd, yd, 1)^T, and bilinearly interpolates
    from src_img.

    Args:
        src_img: Source image (H_s, W_s, C).
        H: 3x3 homography matrix mapping src coordinates to dst coordinates.
        output_shape: (height, width) of the destination image canvas.

    Returns:
        warped_img: Warped image of shape (output_shape[0], output_shape[1], C).
        valid_mask: Boolean mask of shape (output_shape[0], output_shape[1]).
    """
    out_h, out_w = output_shape[:2]
    H_inv = np.linalg.inv(H)

    # Generate meshgrid of all destination pixel coordinates
    x_d, y_d = np.meshgrid(np.arange(out_w, dtype=np.float64),
                           np.arange(out_h, dtype=np.float64))

    # Flatten coordinates to homogeneous format (3, N)
    ones = np.ones_like(x_d)
    pts_dst_homo = np.stack([x_d, y_d, ones], axis=0).reshape(3, -1)

    # Inverse mapping: pts_src_homo = H_inv * pts_dst_homo
    pts_src_homo = H_inv @ pts_dst_homo

    # Perspective division
    z = pts_src_homo[2, :]
    z_safe = np.where(np.abs(z) < 1e-12, 1e-12 * np.sign(z + 1e-15), z)
    x_s = (pts_src_homo[0, :] / z_safe).reshape(out_h, out_w)
    y_s = (pts_src_homo[1, :] / z_safe).reshape(out_h, out_w)

    warped_img, valid_mask = bilinear_interpolate_vectorized(src_img, x_s, y_s)
    return warped_img, valid_mask


def overlay_ar_frame(
    scene_frame: np.ndarray,
    ar_frame: np.ndarray,
    H_cover_to_frame: np.ndarray,
    book_shape: Tuple[int, int]
) -> np.ndarray:
    """
    Overlays an AR frame onto the planar book cover in scene_frame (Section 1.5).

    Args:
        scene_frame: Background video frame (H_vid, W_vid, 3).
        ar_frame: Cropped AR movie frame (H_ar, W_ar, 3).
        H_cover_to_frame: 3x3 homography mapping book template -> video frame.
        book_shape: (height, width) of the book cover template.

    Returns:
        output_frame: Scene frame with book cover replaced by warped AR frame.
    """
    out = scene_frame.copy()
    h_vid, w_vid = scene_frame.shape[:2]
    h_ar, w_ar = ar_frame.shape[:2]
    h_bk, w_bk = book_shape[:2]

    # Scale homography if AR frame dimensions differ from book template
    # H_ar_to_cover: maps AR frame coordinates -> book cover coordinates
    scale_x = (w_bk - 1.0) / float(w_ar - 1.0) if w_ar > 1 else 1.0
    scale_y = (h_bk - 1.0) / float(h_ar - 1.0) if h_ar > 1 else 1.0
    S = np.array([
        [scale_x, 0.0, 0.0],
        [0.0, scale_y, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # Total homography mapping AR frame -> video frame
    H_ar_to_frame = H_cover_to_frame @ S

    # Warp AR frame onto canvas of size (h_vid, w_vid)
    warped_ar, valid_mask = warp_image_inverse(ar_frame, H_ar_to_frame, (h_vid, w_vid))

    # Composite: replace scene pixels where AR frame is valid
    out[valid_mask] = warped_ar[valid_mask]
    return out
