"""
Main CLI Application for Part 1: Augmented Reality with Planar Homographies.
Generates:
1. Top-50 correspondence visualization (Section 1.1).
2. Computed 3x3 Homography parameters verification (Section 1.2).
3. First frame AR overlay (Section 1.5).
4. Full AR video output (Section 1.6).
"""

import argparse
import os
import cv2
import numpy as np

from src.features import get_correspondences, draw_matches_visualization
from src.homography import ransac_homography, compute_homography
from src.ar import process_single_frame_ar, process_ar_video


def parse_args():
    parser = argparse.ArgumentParser(description="Part 1: Augmented Reality with Planar Homographies")
    parser.add_argument("--book_video", type=str, default="data/ar/book.mov",
                        help="Path to the book video (book.mov)")
    parser.add_argument("--ar_video", type=str, default="data/ar/ar_source.mov",
                        help="Path to the AR movie video (ar_source.mov)")
    parser.add_argument("--book_cover", type=str, default="data/ar/book_cover.jpg",
                        help="Path to the book cover template image")
    parser.add_argument("--output_dir", type=str, default="data/output",
                        help="Directory to save generated visual results and video")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="Maximum number of frames to render (default: all)")
    parser.add_argument("--mode", type=str, default="template_to_frame",
                        choices=["template_to_frame", "consecutive_frames"],
                        help="Tracking mode (template_to_frame recommended for drift-free tracking)")
    parser.add_argument("--single_frame_only", action="store_true",
                        help="Only process and save the first frame AR result")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("==========================================================")
    print(" Computer Vision Lab 2: Part 1 - Augmented Reality (AR)   ")
    print("==========================================================")

    # Validate inputs
    if not os.path.exists(args.book_cover):
        print(f"Error: Book cover image not found at '{args.book_cover}'.")
        print("Please place 'book_cover.jpg' in the specified path.")
        return

    if not os.path.exists(args.book_video):
        print(f"Error: Book video not found at '{args.book_video}'.")
        print("Please place 'book.mov' in the specified path.")
        return

    if not os.path.exists(args.ar_video):
        print(f"Error: AR source video not found at '{args.ar_video}'.")
        print("Please place 'ar_source.mov' in the specified path.")
        return

    book_cover = cv2.imread(args.book_cover)
    cap_book = cv2.VideoCapture(args.book_video)
    ret_b, first_frame = cap_book.read()
    cap_book.release()

    if not ret_b or first_frame is None:
        print("Error: Could not read the first frame from the book video.")
        return

    # Section 1.1: Getting Correspondences & Visualizing 50 matches
    print("\n[Step 1.1] Extracting SIFT correspondences...")
    pts_cover, pts_frame, kp_cover, kp_frame, matches = get_correspondences(
        book_cover, first_frame, ratio_threshold=0.75
    )
    print(f"  Found {len(matches)} filtered correspondences.")

    matches_plot_path = os.path.join(args.output_dir, "matches_50.png")
    draw_matches_visualization(
        book_cover, kp_cover, first_frame, kp_frame, matches, max_draw=50,
        save_path=matches_plot_path
    )
    print(f"  Saved 50 correspondences plot to: {matches_plot_path}")

    # Section 1.2: Compute Homography Parameters
    print("\n[Step 1.2] Computing 3x3 Homography Matrix H (Ax = b)...")
    H, inlier_mask = ransac_homography(pts_cover, pts_frame, inlier_threshold=3.0)
    print("  Recovered Homography Matrix H:")
    print(np.array2string(H, precision=4, suppress_small=True))
    print(f"  Inlier count: {np.sum(inlier_mask)} / {len(pts_cover)} ({100 * np.mean(inlier_mask):.1f}%)")

    # Section 1.5: Overlay First Frame
    print("\n[Step 1.5] Generating first frame AR overlay...")
    cap_ar = cv2.VideoCapture(args.ar_video)
    ret_a, first_ar_frame = cap_ar.read()
    cap_ar.release()

    if not ret_a or first_ar_frame is None:
        print("Error: Could not read first frame of AR video.")
        return

    composite_first, H_first, corners = process_single_frame_ar(
        book_cover, first_frame, first_ar_frame
    )
    first_frame_output_path = os.path.join(args.output_dir, "first_frame_ar.png")
    cv2.imwrite(first_frame_output_path, composite_first)
    print(f"  Saved first frame AR overlay to: {first_frame_output_path}")

    if args.single_frame_only:
        print("\nSingle frame flag set. Completed successfully!")
        return

    # Section 1.6: Full AR Video Generation
    print("\n[Step 1.6] Generating complete AR video...")
    output_video_path = os.path.join(args.output_dir, "ar_output.mp4")
    num_rendered = process_ar_video(
        book_video_path=args.book_video,
        ar_source_video_path=args.ar_video,
        book_cover_path=args.book_cover,
        output_video_path=output_video_path,
        mode=args.mode,
        max_frames=args.max_frames
    )
    print(f"\nAll Part 1 deliverables generated successfully! Total frames: {num_rendered}")
    print(f"Video saved at: {output_video_path}")


if __name__ == '__main__':
    main()
