"""
Augmented Reality (AR) Video Processing Engine.
Implements:
1. Section 1.5: Single-frame replacement (AR overlay on Frame 0).
2. Section 1.6: Full video AR generation (template-to-frame matching and consecutive-frame tracking).
"""

from typing import Optional, Tuple
import os
import cv2
import numpy as np

from src.features import get_correspondences, extract_sift_features
from src.homography import ransac_homography, apply_homography
from src.warp import crop_ar_frame_central, overlay_ar_frame, get_book_corners_in_frame, detect_letterbox_bbox


def process_single_frame_ar(
    book_cover: np.ndarray,
    first_video_frame: np.ndarray,
    first_ar_frame: np.ndarray,
    ratio_threshold: float = 0.75,
    inlier_threshold: float = 3.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Implements Section 1.5:
    Replaces the book in the first video frame with the first cropped frame of the movie video.

    Returns:
        composite_frame: Video frame with AR overlay.
        H: Recovered homography matrix mapping book cover -> video frame.
        book_corners: (4, 2) projected corners of the book in the video frame.
    """
    h_bk, w_bk = book_cover.shape[:2]
    target_ar = w_bk / float(h_bk)

    # Crop AR movie frame to match book aspect ratio
    cropped_ar = crop_ar_frame_central(first_ar_frame, target_ar)

    # Find correspondences between book template and video frame
    pts_cover, pts_frame, kp_bk, kp_fr, matches = get_correspondences(
        book_cover, first_video_frame, ratio_threshold=ratio_threshold
    )

    if len(pts_cover) < 4:
        raise ValueError(f"Insufficient correspondences found: {len(pts_cover)} < 4.")

    # Robust homography estimation
    H, inlier_mask = ransac_homography(pts_cover, pts_frame, inlier_threshold=inlier_threshold)

    # Project book corners
    book_corners = get_book_corners_in_frame(book_cover, H)

    # Warp and overlay
    composite_frame = overlay_ar_frame(
        first_video_frame, cropped_ar, H, (h_bk, w_bk)
    )

    return composite_frame, H, book_corners


def process_ar_video(
    book_video_path: str,
    ar_source_video_path: str,
    book_cover_path: str,
    output_video_path: str,
    mode: str = 'template_to_frame',
    max_frames: Optional[int] = None,
    ratio_threshold: float = 0.75,
    inlier_threshold: float = 3.0,
    fps_override: Optional[float] = None
) -> int:
    """
    Implements Section 1.6:
    Iterates over all frames of book.mov and ar_source.mov,
    overlays each cropped AR frame onto the corresponding book position,
    and writes the final composite video to disk.

    Args:
        book_video_path: Path to scene video (book.mov).
        ar_source_video_path: Path to movie video (ar_source.mov).
        book_cover_path: Path to book cover template image.
        output_video_path: Destination path for rendered AR video.
        mode: 'template_to_frame' (recommended: zero drift) or 'consecutive_frames'.
        max_frames: Optional limit on number of frames to process (useful for testing).
        ratio_threshold: Lowe's ratio test threshold.
        inlier_threshold: RANSAC inlier threshold in pixels.
        fps_override: Custom FPS (defaults to book video FPS).

    Returns:
        total_frames_processed: Number of frames successfully rendered.
    """
    book_cover = cv2.imread(book_cover_path)
    if book_cover is None:
        raise FileNotFoundError(f"Could not load book cover from: {book_cover_path}")

    h_bk, w_bk = book_cover.shape[:2]
    target_ar = w_bk / float(h_bk)

    cap_book = cv2.VideoCapture(book_video_path)
    cap_ar = cv2.VideoCapture(ar_source_video_path)

    if not cap_book.isOpened():
        raise FileNotFoundError(f"Could not open book video: {book_video_path}")
    if not cap_ar.isOpened():
        raise FileNotFoundError(f"Could not open AR source video: {ar_source_video_path}")

    # Video properties
    fps = fps_override or cap_book.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap_book.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_book.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_book_frames = int(cap_book.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(output_video_path) or '.', exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Precompute book cover SIFT keypoints and descriptors once
    kp_cover, desc_cover = extract_sift_features(book_cover)
    bf_matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    # Determine stable letterbox bounds from the AR source video (avoids per-frame noise in dark scenes)
    ret_test, test_ar = cap_ar.read()
    cap_ar.set(cv2.CAP_PROP_POS_FRAMES, 0)
    stable_letterbox_bbox = detect_letterbox_bbox(test_ar) if ret_test and test_ar is not None else None

    prev_frame = None
    prev_H = None
    frame_idx = 0

    print(f"Starting AR Video Generation: {width}x{height} @ {fps:.2f} fps ({total_book_frames} total frames)...")

    while True:
        if max_frames is not None and frame_idx >= max_frames:
            break

        ret_book, frame_book = cap_book.read()
        ret_ar, frame_ar = cap_ar.read()

        if not ret_book:
            break

        # If AR video ends before book video, loop AR video back to beginning
        if not ret_ar or frame_ar is None:
            cap_ar.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_ar, frame_ar = cap_ar.read()
            if not ret_ar:
                break

        # Crop AR frame to book aspect ratio using stable letterbox window
        cropped_ar = crop_ar_frame_central(frame_ar, target_ar, letterbox_bbox=stable_letterbox_bbox)

        H_current = None

        if mode == 'template_to_frame':
            # Extract features for current frame
            kp_frame, desc_frame = extract_sift_features(frame_book)

            if desc_frame is not None and len(desc_frame) >= 2 and desc_cover is not None:
                raw_matches = bf_matcher.knnMatch(desc_cover, desc_frame, k=2)
                good_matches = [
                    m for m, n in raw_matches
                    if len((m, n)) == 2 and m.distance < ratio_threshold * n.distance
                ]

                if len(good_matches) >= 4:
                    pts_cover = np.float32([kp_cover[m.queryIdx].pt for m in good_matches])
                    pts_frame = np.float32([kp_frame[m.trainIdx].pt for m in good_matches])
                    try:
                        H_cand, inliers = ransac_homography(
                            pts_cover, pts_frame, inlier_threshold=inlier_threshold
                        )
                        if np.sum(inliers) >= 8:
                            H_current = H_cand
                    except Exception:
                        pass

            # Fallback to consecutive frame tracking if template matching has low confidence
            if H_current is None and prev_frame is not None and prev_H is not None:
                pts_prev, pts_curr, _, _, _ = get_correspondences(
                    prev_frame, frame_book, ratio_threshold=ratio_threshold
                )
                if len(pts_prev) >= 4:
                    try:
                        H_rel, inliers = ransac_homography(
                            pts_prev, pts_curr, inlier_threshold=inlier_threshold
                        )
                        if np.sum(inliers) >= 8:
                            H_current = H_rel @ prev_H
                    except Exception:
                        pass

        elif mode == 'consecutive_frames':
            # Consecutive frame tracking
            if prev_frame is None or prev_H is None:
                pts_cover, pts_frame, _, _, _ = get_correspondences(
                    book_cover, frame_book, ratio_threshold=ratio_threshold
                )
                H_current, _ = ransac_homography(
                    pts_cover, pts_frame, inlier_threshold=inlier_threshold
                )
            else:
                pts_prev, pts_curr, _, _, _ = get_correspondences(
                    prev_frame, frame_book, ratio_threshold=ratio_threshold
                )
                H_rel, _ = ransac_homography(
                    pts_prev, pts_curr, inlier_threshold=inlier_threshold
                )
                H_current = H_rel @ prev_H

        # If tracking lost completely, hold previous homography
        if H_current is None:
            H_current = prev_H

        if H_current is not None:
            try:
                composite = overlay_ar_frame(
                    frame_book, cropped_ar, H_current, (h_bk, w_bk)
                )
                prev_H = H_current
            except Exception:
                composite = frame_book
        else:
            composite = frame_book

        writer.write(composite)
        prev_frame = frame_book.copy()
        frame_idx += 1

        if frame_idx % 30 == 0:
            print(f"Rendered frame {frame_idx}/{total_book_frames}...")

    cap_book.release()
    cap_ar.release()
    writer.release()

    print(f"AR Video processing complete: {frame_idx} frames written to {output_video_path}.")
    return frame_idx
