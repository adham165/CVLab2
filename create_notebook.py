import os
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
cells = []

# Cell 1: Title and Header
cells.append(new_markdown_cell("""# Computer Vision Lab 2
## Augmented Reality with Planar Homographies & Image Mosaics

**Course:** CSE: Computer Vision  
**Faculty of Engineering, Alexandria University**  
**Department:** Computer and Systems Engineering  

**Team Members:**
- **Adham Anas Ahmed**
- **Badr El-Sayed Glal**

---
### Notebook Overview
This notebook interactively executes all functions from the project modules and visualizes all intermediate and final outputs:
1. **Part 1: Augmented Reality (AR) with Planar Homographies**
   - 1.1 SIFT feature extraction, KNN matching ($k=2$), Lowe's ratio test, and Top 50 matches plot.
   - 1.2 Custom analytical Homography ($Ax = b$, $H_{3,3}=1$), RANSAC outlier rejection, and point reprojection verification.
   - 1.3 Book corner coordinate projection in video frames.
   - 1.4 Cinematic letterbox border trimming and central aspect ratio cropping.
   - 1.5 First frame AR video overlay.
   - 1.6 Full video synthesis and multi-frame tracking demonstration.
2. **Part 2: Image Mosaics (Panorama Stitching)**
   - 2.1 - 2.3 Two-Image Panorama on Provided Dataset (UT Austin Campus).
   - 2.4 Custom Two-Image Panorama of Choice (Harbor Boats Benchmark).
3. **Section 3: Bonus (Three-Image Panoramic Mosaic)**
   - Sequential vs. Center-Referenced order comparison on Shanghai Skyline views.
"""))

# Cell 2: Imports & Environment Setup
cells.append(new_code_cell("""import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Ensure matplotlib inline plotting is crisp
%matplotlib inline
plt.rcParams['figure.dpi'] = 110
plt.rcParams['font.size'] = 10

# Import modular algorithms from src/
from src.features import (
    get_correspondences,
    draw_matches_visualization,
    extract_sift_features,
    match_features_knn
)
from src.homography import (
    compute_homography,
    apply_homography,
    compute_reprojection_error,
    ransac_homography
)
from src.warp import (
    get_image_corners,
    get_book_corners_in_frame,
    remove_letterbox_borders,
    crop_ar_frame_central,
    warp_image_inverse,
    overlay_ar_frame
)
from src.ar import (
    process_single_frame_ar,
    process_ar_video
)
from src.panorama import (
    stitch_two_images,
    stitch_three_images
)

print("All modules and packages imported successfully!")
"""))

# Cell 3: Helper visualization function
cells.append(new_code_cell("""def show_bgr_image(img, title="", figsize=(9, 6)):
    \"\"\"Helper to display OpenCV BGR image in matplotlib RGB format.\"\"\"
    plt.figure(figsize=figsize)
    if len(img.shape) == 2:
        plt.imshow(img, cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title, fontsize=12, fontweight='bold', pad=8)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

def show_side_by_side(images, titles, figsize=(15, 5)):
    \"\"\"Helper to display multiple images in a single row.\"\"\"
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for ax, img, title in zip(axes, images, titles):
        if len(img.shape) == 2:
            ax.imshow(img, cmap='gray')
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
        ax.axis('off')
    plt.tight_layout()
    plt.show()
"""))

# Cell 4: Part 1 - Section 1.1 Markdown
cells.append(new_markdown_cell("""---
## Part 1: Augmented Reality with Planar Homographies

### 1.1 Getting SIFT Correspondences
We extract local invariant visual features using **SIFT (Scale-Invariant Feature Transform)**:
1. Detect keypoints and compute 128-dimensional descriptors on the textbook cover (`cv_cover.jpg`) and Frame 0 of `book.mov`.
2. Find matches using **Brute-Force Matcher with KNN ($k=2$)**.
3. Apply **Lowe's Ratio Test** with threshold $\\tau = 0.75$:
   $$\\frac{\\|d_{query} - d_{m}\\|_2}{\\|d_{query} - d_{n}\\|_2} < 0.75$$
4. Select the top 50 matches and visualize them side-by-side.
"""))

# Cell 5: Part 1 - Section 1.1 Code
cells.append(new_code_cell("""# 1. Load book cover template and video frame 0
book_img = cv2.imread('assignment_2_materials/cv_cover.jpg')

cap = cv2.VideoCapture('assignment_2_materials/book.mov')
ret, frame0 = cap.read()
cap.release()

assert book_img is not None, "Failed to load cv_cover.jpg"
assert ret and frame0 is not None, "Failed to read frame 0 of book.mov"

print(f"Book cover dimensions : {book_img.shape} (H x W x C)")
print(f"Video frame dimensions: {frame0.shape} (H x W x C)")

# 2. Extract SIFT & Match
pts_book, pts_frame, kp_book, kp_frame, matches = get_correspondences(
    book_img, frame0, ratio_threshold=0.75, max_matches=50
)

print(f"\\nExtracted SIFT Keypoints in book cover: {len(kp_book)}")
print(f"Extracted SIFT Keypoints in video frame : {len(kp_frame)}")
print(f"Selected top {len(matches)} filtered correspondences.")

# 3. Visualize top 50 matches
match_vis = draw_matches_visualization(
    book_img, kp_book, frame0, kp_frame, matches, max_draw=50
)
show_bgr_image(match_vis, title="Section 1.1: Top 50 SIFT Correspondences (Book Cover <-> Video Frame 0)", figsize=(15, 6))
"""))

# Cell 6: Part 1 - Section 1.2 Markdown
cells.append(new_markdown_cell("""### 1.2 Compute Homography Parameters ($Ax = b$) & Reprojection Verification
We implement a custom homography solver from scratch:
- A projective transformation relates points $p = [x, y, 1]^T$ to $p' = [x', y', 1]^T$:
  $$\\lambda p' = H p$$
- Setting $h_{33} = 1$ yields an 8-parameter system of linear equations $Ax = b$ for $n \\ge 4$ pairs:
  $$\\begin{bmatrix}
  x_i & y_i & 1 & 0 & 0 & 0 & -x_i x'_i & -y_i x'_i \\\\
  0 & 0 & 0 & x_i & y_i & 1 & -x_i y'_i & -y_i y'_i
  \\end{bmatrix}
  \\begin{bmatrix} h_{11} \\\\ h_{12} \\\\ \\dots \\\\ h_{32} \\end{bmatrix}
  =
  \\begin{bmatrix} x'_i \\\\ y'_i \\end{bmatrix}$$
- We embed this analytical solver inside a **4-point RANSAC loop** to reject spurious feature matches.
- We verify accuracy by projecting sample points from the book cover into the video frame.
"""))

# Cell 7: Part 1 - Section 1.2 Code
cells.append(new_code_cell("""# Get all matches (untruncated) for RANSAC estimation
all_pts_book, all_pts_frame, _, _, _ = get_correspondences(
    book_img, frame0, ratio_threshold=0.75, max_matches=None
)

# Estimate Homography using our custom analytical solver + RANSAC
H, inlier_mask = ransac_homography(
    all_pts_book, all_pts_frame, num_iters=2500, inlier_threshold=3.0
)
num_inliers = int(np.sum(inlier_mask))

print(f"Total candidate matches : {len(all_pts_book)}")
print(f"RANSAC consensus inliers: {num_inliers} ({100 * num_inliers / len(all_pts_book):.1f}%)")
print("\\nRecovered Homography Matrix H (Book Cover -> Frame 0):")
print(np.array2string(H, precision=4, suppress_small=True))

# Verification: Map sample test points from book cover to video frame
inlier_pts_book = all_pts_book[inlier_mask]
inlier_pts_frame = all_pts_frame[inlier_mask]
sample_indices = np.linspace(0, len(inlier_pts_book) - 1, 6, dtype=int)

pts_test_src = inlier_pts_book[sample_indices]
pts_test_dst_actual = inlier_pts_frame[sample_indices]
pts_test_dst_projected = apply_homography(H, pts_test_src)

# Visual verification: draw points on book cover and on frame 0
vis_book = book_img.copy()
vis_frame = frame0.copy()
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]

for i, (pt_s, pt_d_proj, pt_d_act) in enumerate(zip(pts_test_src, pts_test_dst_projected, pts_test_dst_actual)):
    col = colors[i % len(colors)]
    # Draw on book cover
    cv2.circle(vis_book, (int(round(pt_s[0])), int(round(pt_s[1]))), 8, col, -1)
    cv2.putText(vis_book, str(i + 1), (int(round(pt_s[0])) + 10, int(round(pt_s[1])) + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    # Draw on video frame (predicted in color, actual as circle)
    cv2.circle(vis_frame, (int(round(pt_d_proj[0])), int(round(pt_d_proj[1]))), 8, col, -1)
    cv2.circle(vis_frame, (int(round(pt_d_act[0])), int(round(pt_d_act[1]))), 14, col, 2)
    cv2.putText(vis_frame, str(i + 1), (int(round(pt_d_proj[0])) + 10, int(round(pt_d_proj[1])) + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

show_side_by_side(
    [vis_book, vis_frame],
    ["Book Cover: Source Points", "Frame 0: Projected Points (Filled) vs Actual Matches (Ring)"],
    figsize=(14, 6)
)
"""))

# Cell 8: Part 1 - Sections 1.3 & 1.4 Markdown
cells.append(new_markdown_cell("""### 1.3 & 1.4 Book Coordinates & Aspect Ratio Video Frame Cropping
- **Section 1.3:** We map the 4 corners of `cv_cover.jpg` $(0,0), (W-1, 0), (W-1, H-1), (0, H-1)$ into the video frame via $p' = \\text{apply\\_homography}(H, p)$.
- **Section 1.4:** The movie video `ar_source.mov` is a $2.35:1$ cinematic widescreen stream packed in a $16:9$ ($640 \\times 360$) container with 44px top/bottom black letterbox padding.
  - We automatically detect and trim the black letterbox bars (`remove_letterbox_borders`).
  - We calculate the book cover aspect ratio:
    $$AR_{book} = \\frac{W_{book}}{H_{book}} = \\frac{350}{440} \\approx 0.795$$
  - We center-crop the active movie frame width to match $AR_{book}$ exactly, guaranteeing **zero distortion, zero stretching, and full-bleed coverage**.
"""))

# Cell 9: Part 1 - Sections 1.3 & 1.4 Code
cells.append(new_code_cell("""# Section 1.3: Calculate book corners in Frame 0
corners_frame0 = get_book_corners_in_frame(book_img, H)
print("Detected Book Quad Corners in Frame 0 (x, y):")
corner_names = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
for name, pt in zip(corner_names, corners_frame0):
    print(f"  {name:12s}: ({pt[0]:.1f}, {pt[1]:.1f})")

# Draw detected book quad on Frame 0
frame0_with_quad = frame0.copy()
pts_int = corners_frame0.astype(np.int32).reshape((-1, 1, 2))
cv2.polylines(frame0_with_quad, [pts_int], isClosed=True, color=(0, 255, 0), thickness=3)

# Section 1.4: Load AR source frame 0
cap_ar = cv2.VideoCapture('assignment_2_materials/ar_source.mov')
ret_ar, ar_frame0 = cap_ar.read()
cap_ar.release()

# 1. Raw container frame (640 x 360 with 44px black bars)
# 2. Trimmed active window (640 x 272)
trimmed_ar = remove_letterbox_borders(ar_frame0)

# 3. Central cropped frame matching book aspect ratio
target_ar = book_img.shape[1] / float(book_img.shape[0])
cropped_ar = crop_ar_frame_central(ar_frame0, target_aspect_ratio=target_ar)

print(f"\\nRaw AR frame shape       : {ar_frame0.shape} (Aspect Ratio: {ar_frame0.shape[1]/ar_frame0.shape[0]:.3f})")
print(f"Active content window     : Shape: {trimmed_ar.shape}")
print(f"Target book aspect ratio  : {target_ar:.3f}")
print(f"Final cropped AR frame    : {cropped_ar.shape} (Aspect Ratio: {cropped_ar.shape[1]/cropped_ar.shape[0]:.3f})")

# Display step-by-step cropping comparison
show_side_by_side(
    [frame0_with_quad, ar_frame0, cropped_ar],
    [
        "Book Quad Detected in Video Frame 0",
        f"Raw AR Movie Frame ({ar_frame0.shape[1]}x{ar_frame0.shape[0]})",
        f"Aspect Ratio Cropped ({cropped_ar.shape[1]}x{cropped_ar.shape[0]})"
    ],
    figsize=(16, 5)
)
"""))

# Cell 10: Part 1 - Section 1.5 Markdown
cells.append(new_markdown_cell("""### 1.5 Overlay the First Frame of the Two Videos
Using inverse warping and polygon masking:
1. We compute the homography between the cropped AR frame corners and the detected book corners.
2. We warp the cropped movie frame onto the video frame coordinates.
3. We composite the warped image onto Frame 0, replacing the book cover seamlessly.
"""))

# Cell 11: Part 1 - Section 1.5 Code
cells.append(new_code_cell("""# Overlay the cropped AR frame onto Frame 0
ar_composite_frame0 = overlay_ar_frame(
    frame0, cropped_ar, H, book_img.shape[:2]
)

show_bgr_image(
    ar_composite_frame0,
    title="Section 1.5: First Frame AR Overlay (Full-Bleed, Zero Distortion)",
    figsize=(12, 7)
)
"""))

# Cell 12: Part 1 - Section 1.6 Markdown
cells.append(new_markdown_cell("""### 1.6 Full AR Application Video Synthesis
The entire video is synthesized by tracking the book across all 641 frames:
- **Drift-Free Architecture:** Precomputes book cover SIFT descriptors once and estimates $H_{cover \\to frame_t}$ directly. If tracking drops due to rapid camera pan/motion blur, the system smoothly falls back to consecutive inter-frame tracking $H_{t-1 \\to t}$.
- Below, we sample and display 4 representative frames along the generated video `output/ar_output.mp4`.
"""))

# Cell 13: Part 1 - Section 1.6 Code
cells.append(new_code_cell("""# Extract representative sample frames from output/ar_output.mp4
video_path = 'output/ar_output.mp4'
assert os.path.exists(video_path), f"Video not found at {video_path}"

cap_out = cv2.VideoCapture(video_path)
total_frames = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap_out.get(cv2.CAP_PROP_FPS)

sample_indices = [0, total_frames // 4, total_frames // 2, int(total_frames * 0.85)]
sample_frames = []
sample_titles = []

for idx in sample_indices:
    cap_out.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, f = cap_out.read()
    if ret:
        sample_frames.append(f)
        sample_titles.append(f"Frame {idx} / {total_frames} (t = {idx/fps:.1f}s)")
cap_out.release()

print(f"Total Video Frames: {total_frames} @ {fps:.1f} FPS (Duration: {total_frames/fps:.1f}s)")
show_side_by_side(sample_frames, sample_titles, figsize=(16, 5))
"""))

# Cell 14: Part 2 Markdown
cells.append(new_markdown_cell("""---
## Part 2: Image Mosaics (Panorama Stitching)

### 2.1 - 2.3 Two-Image Panorama on Provided Dataset (UT Austin Campus)
1. **Correspondences & Homography:** SIFT features + KNN ($k=2$) + Lowe's ratio test filter matches, and our custom $Ax=b$ RANSAC solver computes $H_{2 \\to 1}$.
2. **Inverse Warping with Bilinear Interpolation:**
   - Every destination canvas pixel $(x_d, y_d)$ is mapped back to source coordinates $(x_s, y_s) = H^{-1} [x_d, y_d, 1]^T$.
   - Sub-pixel values are interpolated from the 4 surrounding pixels.
3. **Canvas Extents & Origin Translation:**
   - Global canvas bounding box is computed over all projected corners.
   - Translation matrix $T$ shifts the origin so no image content is clipped.
"""))

# Cell 15: Part 2 - Code (Provided Dataset)
cells.append(new_code_cell("""# Load provided panorama images
pano1 = cv2.imread('assignment_2_materials/pano_image1.jpg')
pano2 = cv2.imread('assignment_2_materials/pano_image2.jpg')

assert pano1 is not None and pano2 is not None, "Failed to load provided panorama images"

print(f"Pano View 1 (Reference) Shape: {pano1.shape}")
print(f"Pano View 2 (Warped)    Shape: {pano2.shape}")

# Stitch with standard overlay (Section 2.3: leaving unmapped areas black)
mosaic_austin, H_austin, meta_austin = stitch_two_images(pano1, pano2, blend_mode='overlay')

print(f"\\nInlier Matches: {meta_austin['num_inliers']} / {meta_austin['total_matches']} ({100 * meta_austin['inlier_ratio']:.1f}%)")
print(f"Canvas Shape  : {meta_austin['canvas_shape']}")

show_side_by_side(
    [pano1, pano2],
    ["View 1 (Reference)", "View 2 (Overlapping)"],
    figsize=(14, 5)
)

show_bgr_image(
    mosaic_austin,
    title="Section 2.3: Two-Image Panorama (UT Austin Campus - Standard Overlay)",
    figsize=(14, 7)
)
"""))

# Cell 16: Part 2 - Custom Example Markdown
cells.append(new_markdown_cell("""### 2.4 Custom Two-Image Panorama of Choice (Harbor Boats Benchmark)
To demonstrate the generality of our pipeline on a completely distinct, uncurated scene, we evaluate our algorithm on two wide-angle photographic views of a harbor with boats (`custom_boat1.jpg` and `custom_boat2.jpg` from the OpenCV benchmark dataset).
"""))

# Cell 17: Part 2 - Custom Example Code
cells.append(new_code_cell("""# Load custom boat images
boat1 = cv2.imread('assignment_2_materials/custom_boat1.jpg')
boat2 = cv2.imread('assignment_2_materials/custom_boat2.jpg')

assert boat1 is not None and boat2 is not None, "Failed to load custom boat images"

# Extract matches and visualize top 50
pts_b1, pts_b2, kp_b1, kp_b2, matches_boats = get_correspondences(
    boat1, boat2, ratio_threshold=0.75, max_matches=50
)
boat_matches_vis = draw_matches_visualization(boat1, kp_b1, boat2, kp_b2, matches_boats, max_draw=50)

show_bgr_image(
    boat_matches_vis,
    title="Custom Dataset: Top 50 Correspondences (Harbor Boats)",
    figsize=(14, 5)
)

# Stitch the two images
mosaic_boats, H_boats, meta_boats = stitch_two_images(boat1, boat2, blend_mode='overlay')
print(f"Boats Inliers: {meta_boats['num_inliers']} / {meta_boats['total_matches']} ({100 * meta_boats['inlier_ratio']:.1f}%)")
print(f"Mosaic Dimensions: {meta_boats['canvas_shape']}")

show_bgr_image(
    mosaic_boats,
    title="Custom Dataset: Two-Image Mosaic (Harbor Boats - Standard Overlay)",
    figsize=(14, 6)
)
"""))

# Cell 18: Section 3 Bonus Markdown
cells.append(new_markdown_cell("""---
## Section 3: Bonus (Three-Image Panoramic Mosaic)
We stitch 3 overlapping views (`shanghai-21.png`, `shanghai-22.png`, `shanghai-23.png`).

### Stitching Order Comparison:
- **Sequential ($I_1 \\to I_2 \\to I_3$):** Image 2 is warped to Image 1, and Image 3 is warped to the composite. This compounds projective distortion toward the outer edge.
- **Center-Referenced ($I_2 \\leftarrow I_1, I_2 \\leftarrow I_3$):** Image 2 (the central view) is used as the base reference plane. Both left and right views are warped toward the center, which halves the maximum angular warp and preserves natural architectural proportions.
"""))

# Cell 19: Section 3 Bonus Code
cells.append(new_code_cell("""# Load the 3 Shanghai images
shanghai1 = cv2.imread('assignment_2_materials/shanghai-21.png')
shanghai2 = cv2.imread('assignment_2_materials/shanghai-22.png')
shanghai3 = cv2.imread('assignment_2_materials/shanghai-23.png')

assert shanghai1 is not None and shanghai2 is not None and shanghai3 is not None, "Failed to load Shanghai images"

# Show the 3 input views
show_side_by_side(
    [shanghai1, shanghai2, shanghai3],
    ["View 1 (Left: shanghai-21)", "View 2 (Center: shanghai-22)", "View 3 (Right: shanghai-23)"],
    figsize=(16, 4)
)

# 1. Center-Referenced Stitching
mosaic_center, _ = stitch_three_images(
    shanghai1, shanghai2, shanghai3, order='center_reference'
)

# 2. Sequential Stitching
mosaic_seq, _ = stitch_three_images(
    shanghai1, shanghai2, shanghai3, order='sequential'
)

show_bgr_image(
    mosaic_center,
    title="Section 3 Bonus: Center-Referenced 3-Image Mosaic (Optimal Perspective)",
    figsize=(15, 6)
)

show_bgr_image(
    mosaic_seq,
    title="Section 3 Bonus: Sequential 3-Image Mosaic (Compounded Edge Distortion)",
    figsize=(15, 6)
)
"""))

# Cell 20: Conclusion / Summary Markdown
cells.append(new_markdown_cell("""---
## Summary of Results

All required deliverables have been verified and generated:
1. **Top 50 SIFT Matches:** Successfully extracted and plotted for both AR book tracking and panorama pairs.
2. **Homography Estimation:** Custom analytical solver ($Ax = b$) with RANSAC robustly estimates projective matrices.
3. **AR Overlay:** Full-bleed, letterbox-trimmed AR video overlay generated with zero distortion.
4. **Image Mosaics:** Custom inverse warping with bilinear interpolation correctly stitches 2-image panoramas (UT Austin & Harbor Boats) and 3-image bonus panoramas (Shanghai).
"""))

nb.cells = cells
output_nb_path = 'Assignment_2_Walkthrough.ipynb'
with open(output_nb_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Created notebook at: {output_nb_path} with {len(cells)} cells.")
