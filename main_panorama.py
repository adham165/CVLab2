"""
Main CLI Application for Part 2: Image Mosaics & Section 3 Bonus.
Generates:
1. Two-image panorama mosaic (Section 2.1 - 2.3).
2. Three-image sequential / center-referenced panorama mosaic (Section 3 Bonus).
"""

import argparse
import os
import cv2
import numpy as np

from src.panorama import stitch_two_images, stitch_three_images


def parse_args():
    parser = argparse.ArgumentParser(description="Part 2: Image Mosaics & Panorama Stitching")
    parser.add_argument("--img1", type=str, required=True,
                        help="Path to the first image (view 1 / base image)")
    parser.add_argument("--img2", type=str, required=True,
                        help="Path to the second image (view 2 / overlapping image)")
    parser.add_argument("--img3", type=str, default=None,
                        help="Path to the third image (optional, for Section 3 Bonus)")
    parser.add_argument("--output", type=str, default="data/output/panorama_result.png",
                        help="Path to save the output panorama image")
    parser.add_argument("--blend", type=str, default="overlay", choices=["overlay", "feather"],
                        help="Blending method: 'overlay' (per Sec 2.3) or 'feather' (smooth)")
    parser.add_argument("--order", type=str, default="sequential",
                        choices=["sequential", "center_reference"],
                        help="Order for 3-image bonus stitching: 'sequential' or 'center_reference'")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    print("==========================================================")
    print(" Computer Vision Lab 2: Part 2 - Image Mosaics / Panorama  ")
    print("==========================================================")

    # Validate inputs
    if not os.path.exists(args.img1):
        print(f"Error: Image 1 not found at '{args.img1}'.")
        return
    if not os.path.exists(args.img2):
        print(f"Error: Image 2 not found at '{args.img2}'.")
        return

    img1 = cv2.imread(args.img1)
    img2 = cv2.imread(args.img2)

    if img1 is None or img2 is None:
        print("Error: Could not load one or both images.")
        return

    if args.img3 is not None:
        if not os.path.exists(args.img3):
            print(f"Error: Image 3 not found at '{args.img3}'.")
            return
        img3 = cv2.imread(args.img3)
        if img3 is None:
            print("Error: Could not load Image 3.")
            return

        print(f"\n[Section 3 Bonus] Stitching 3 images with order '{args.order}'...")
        mosaic, homographies = stitch_three_images(
            img1, img2, img3, order=args.order
        )
        print(f"  Stitched 3 images into canvas of shape: {mosaic.shape}")
        cv2.imwrite(args.output, mosaic)
        print(f"  Saved 3-image panorama to: {args.output}")

    else:
        print("\n[Section 2.3] Stitching 2 images...")
        mosaic, H, meta = stitch_two_images(
            img1, img2, blend_mode=args.blend
        )
        print(f"  Homography Matrix H (view 2 -> view 1):")
        print(np.array2string(H, precision=4, suppress_small=True))
        print(f"  Inliers: {meta['num_inliers']} / {meta['total_matches']} ({100 * meta['inlier_ratio']:.1f}%)")
        print(f"  Final Canvas Dimensions: {meta['canvas_shape']}")

        cv2.imwrite(args.output, mosaic)
        print(f"  Saved 2-image panorama to: {args.output}")


if __name__ == '__main__':
    main()
