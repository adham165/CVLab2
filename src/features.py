"""
Feature extraction and correspondence matching module.
Implements SIFT keypoint detection, Brute Force KNN (k=2) matching,
and Lowe's ratio test as specified in Section 1.1 and 2.1 of the assignment.
"""

from typing import List, Optional, Tuple
import cv2
import numpy as np


def extract_sift_features(
    image: np.ndarray
) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """
    Extracts SIFT keypoints and descriptors from an input image.

    Args:
        image: Input image (BGR or grayscale).

    Returns:
        keypoints: List of cv2.KeyPoint objects.
        descriptors: Array of shape (N, 128) containing SIFT descriptors.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_features_knn(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_threshold: float = 0.75
) -> List[cv2.DMatch]:
    """
    Matches descriptors using OpenCV Brute Force Matcher with KNN (k=2)
    and applies Lowe's ratio test.

    Args:
        desc1: Descriptors from query image (N1, 128).
        desc2: Descriptors from train image (N2, 128).
        ratio_threshold: Lowe's ratio threshold (default 0.75).

    Returns:
        good_matches: Filtered list of cv2.DMatch objects passing ratio check.
    """
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []

    # Using L2 norm for SIFT descriptors
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw_matches = bf.knnMatch(desc1, desc2, k=2)

    good_matches: List[cv2.DMatch] = []
    for match_pair in raw_matches:
        if len(match_pair) == 2:
            m, n = match_pair
            # Lowe's ratio test: m is closest, n is 2nd closest
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)

    # Sort matches by descriptor distance (ascending: best first)
    good_matches.sort(key=lambda m: m.distance)
    return good_matches


def get_correspondences(
    img1: np.ndarray,
    img2: np.ndarray,
    ratio_threshold: float = 0.75,
    max_matches: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, List[cv2.KeyPoint], List[cv2.KeyPoint], List[cv2.DMatch]]:
    """
    End-to-end correspondence extraction pipeline:
    SIFT -> KNN (k=2) -> Lowe's Ratio Filter -> (x, y) coordinates.

    Args:
        img1: First / Query image (e.g. book cover template).
        img2: Second / Train image (e.g. video frame).
        ratio_threshold: Lowe's ratio threshold.
        max_matches: Maximum number of matches to return (e.g. 50).

    Returns:
        pts1: (N, 2) numpy array of (x, y) coordinates in img1.
        pts2: (N, 2) numpy array of (x, y) coordinates in img2.
        kp1: Keypoints in img1.
        kp2: Keypoints in img2.
        matches: Filtered DMatch list.
    """
    kp1, desc1 = extract_sift_features(img1)
    kp2, desc2 = extract_sift_features(img2)

    good_matches = match_features_knn(desc1, desc2, ratio_threshold=ratio_threshold)

    if max_matches is not None and len(good_matches) > max_matches:
        good_matches = good_matches[:max_matches]

    if not good_matches:
        return np.empty((0, 2)), np.empty((0, 2)), kp1, kp2, []

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    return pts1, pts2, kp1, kp2, good_matches


def draw_matches_visualization(
    img1: np.ndarray,
    kp1: List[cv2.KeyPoint],
    img2: np.ndarray,
    kp2: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
    max_draw: int = 50,
    save_path: Optional[str] = None
) -> np.ndarray:
    """
    Visualizes point correspondences side-by-side using cv2.drawMatches.
    Matches are drawn as lines connecting the keypoints across the two views.
    """
    display_matches = matches[:max_draw] if len(matches) > max_draw else matches

    draw_params = dict(
        matchColor=(0, 255, 0),       # Green match lines
        singlePointColor=(255, 0, 0), # Blue keypoints
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    vis = cv2.drawMatches(img1, kp1, img2, kp2, display_matches, None, **draw_params)

    if save_path is not None:
        cv2.imwrite(save_path, vis)

    return vis
