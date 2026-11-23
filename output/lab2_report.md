# Computer Vision Lab 2 Report
## Augmented Reality with Planar Homographies & Image Mosaics

**Course:** CSE: Computer Vision  
**Faculty of Engineering, Alexandria University**  
**Department:** Computer and Systems Engineering  

**Team Members:**
- **Adham Anas Ahmed**
- **Badr El-Sayed Glal**

---

## 1. Introduction

In this laboratory, we investigated the projective geometry of planar surfaces and homographies. The assignment is structured in two major sections:
1. **Part 1: Augmented Reality (AR) with Planar Homographies:** Detecting a planar book cover across a moving camera video sequence, estimating the frame-to-frame projective homography, and overlaying a movie video stream onto the book plane in real time.
2. **Part 2: Image Mosaics (Panorama Stitching):** Identifying overlapping regions between multiple wide-angle photographic views, computing relative planar homographies, and warping them into a common canvas reference plane via custom inverse warping with bilinear interpolation.
3. **Section 3 (Bonus):** Extending pairwise panorama stitching to 3-image panoramic compositing, comparing sequential vs. center-referenced projection order.

---

## 2. Part 1: Augmented Reality with Planar Homographies

### 2.1 Feature Detection & Correspondences (Section 1.1)
To track the book cover in the video sequence, we extract local invariant visual features using the Scale-Invariant Feature Transform (**SIFT**):
- **Keypoint Detection & Description:** SIFT detects scale-space extrema in Difference-of-Gaussians (DoG) representations and constructs 128-dimensional gradient orientation histograms.
- **Brute Force Matching:** Feature descriptors from the reference book cover $I_{book}$ and the video frame $F_t$ are matched using Euclidean $L_2$ distance.
- **KNN with $k=2$ and Lowe's Ratio Test:** For each query feature, we retrieve its two nearest neighbors $m$ (closest) and $n$ (second closest). We accept $m$ only if:
  $$\frac{\|d_{query} - d_{m}\|_2}{\|d_{query} - d_{n}\|_2} < \tau \quad (\tau = 0.75)$$
  This eliminates ambiguous, non-distinctive matches resulting from repetitive background textures.

#### Result: Top-50 Correspondences
As shown below, the top 50 correspondences correctly lock onto distinctive text characters, title letters, and cave painting drawings on the book cover:

![Top 50 Matches](matches_50.png)

---

### 2.2 Analytical Homography Estimation ($Ax = b$) (Section 1.2)
A 2D planar homography relates points $p = [x, y, 1]^T$ in the template view to corresponding points $p' = [x', y', 1]^T$ in the video frame view:
$$\lambda \begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

Since homography is defined up to a non-zero scale factor, fixing $h_{33} = 1$ leaves 8 unknowns. Expanding the projective relations:
$$x' = \frac{h_{11}x + h_{12}y + h_{13}}{h_{31}x + h_{32}y + 1}, \quad y' = \frac{h_{21}x + h_{22}y + h_{23}}{h_{31}x + h_{32}y + 1}$$

Linearizing into the system $Ax = b$:
$$\begin{bmatrix}
x_i & y_i & 1 & 0 & 0 & 0 & -x_i x'_i & -y_i x'_i \\
0 & 0 & 0 & x_i & y_i & 1 & -x_i y'_i & -y_i y'_i
\end{bmatrix}
\begin{bmatrix}
h_{11} \\ h_{12} \\ h_{13} \\ h_{21} \\ h_{22} \\ h_{23} \\ h_{31} \\ h_{32}
\end{bmatrix}
=
\begin{bmatrix}
x'_i \\ y'_i
\end{bmatrix}$$

For $n \ge 4$ point correspondences, we construct $A \in \mathbb{R}^{2n \times 8}$ and $b \in \mathbb{R}^{2n}$, solving via least squares:
$$x = (A^T A)^{-1} A^T b \quad \text{via} \quad \texttt{np.linalg.lstsq(A, b)}$$

#### Robust Estimation with RANSAC
Because real-world SIFT matching occasionally includes outliers (false correspondences), directly solving least squares over all matches will skew the projection. We embed our analytical solver inside a **4-point RANSAC loop**:
1. Randomly sample 4 correspondence pairs.
2. Solve $Ax = b$ to generate candidate $H_{cand}$.
3. Calculate Euclidean reprojection error: $e_i = \|p'_i - \frac{H p_i}{(H p_i)_z}\|_2$.
4. Classify inliers with $e_i < 3.0$ pixels.
5. Re-estimate $H$ over the maximal consensus inlier set.

On the initial frame, our RANSAC solver identified **466 inliers out of 487 matches (95.7% inlier ratio)** with the recovered matrix:
$$H = \begin{bmatrix} 0.7814 & 0.0056 & 118.6292 \\ -0.0474 & 0.7838 & 76.7476 \\ -0.0001 & -0.0001 & 1.0000 \end{bmatrix}$$

---

### 2.3 Book Coordinates, Cinematic Letterbox Trimming & Aspect Ratio Cropping (Sections 1.3 & 1.4)
- **Book Corner Tracking:** The 4 corners of the textbook cover $C = \{(0,0), (W-1, 0), (W-1, H-1), (0, H-1)\}$ are mapped into the video frame using $p' = \text{apply\_homography}(H, p)$.
- **Cinematic Letterbox Analysis & Automatic Trimming:**
  Inspection of the movie file `ar_source.mov` reveals that the animated video was produced in anamorphic cinematic widescreen ($2.35:1$, $640 \times 272$) and packed into a standard $16:9$ ($640 \times 360$) container with **44 pixels of black padding at the top and 44 pixels at the bottom**.
  - *Naive Cropping Issue:* If one merely center-crops the width of the raw $640 \times 360$ container, the 44px top/bottom black bands remain, resulting in thick black bars across the top and bottom of the book cover in the final AR render.
  - *Automated Border Trimming Solution (`remove_letterbox_borders`):* We implemented an intensity-profile scan over row maxima:
    $$\mathcal{R}_{active} = \{ y \mid \max_{x} I(x, y) > \tau_{black} \}$$
    This dynamically isolates the active content window ($y \in [44, 316]$), discarding the letterbox padding before cropping.
- **Aspect Ratio Central Cropping:**
  With active content isolated, we compute the target aspect ratio of the textbook cover $AR_{book} = 350 / 440 \approx 0.795$. We then center-crop the active movie width from $640$ down to $216$ pixels ($216 / 272 \approx 0.794 \approx AR_{book}$):
  $$W_{crop} = \text{round}(H_{active} \cdot AR_{book}), \quad x_{start} = \frac{W_{active} - W_{crop}}{2}$$
  This guarantees that **100% of the book cover is filled by active video animation** with zero stretching, zero distortion, and zero black bar artifacts.

---

### 2.4 First Frame AR Overlay (Section 1.5)
Using custom inverse warping and polygon masking, the cropped AR movie frame is warped and composited onto the detected book quad in the first frame of `book.mov`:

![First Frame AR Overlay (Full-Bleed, No Black Bars)](first_frame_ar.png)

*Figure: Full-bleed AR overlay on Frame 0. The active animation fills the entire book cover boundary seamlessly with zero letterbox padding.*

---

### 2.5 Video AR Synthesis (Section 1.6)
To generate the full video, we track the book across all 641 frames of `book.mov`.
- **Drift-Free Tracking:** We precompute the book cover SIFT descriptors once, and in each frame $t$ estimate $H_{cover \to frame_t}$ directly. If tracking confidence temporarily drops due to motion blur, the system smoothly falls back to consecutive inter-frame tracking $H_{t-1 \to t}$.
- The rendered video is saved to `ar_output.mp4`.

---

### 2.6 Edge-Case Engineering: Robust Letterbox Window & Full-Bleed Scaling
During multi-frame video synthesis, inspection of transition frames (frames 28–83, where the Kung Fu Panda scene fades to black) revealed an edge-case artifact:
1. **Dynamic Letterbox Collapse on Dark Frames:** In dark frames, pixel values are near zero ($mean \approx 0.009$). Minor video compression artifacts produced an isolated cluster of 14 rows and 9 columns with intensity $\sim 20\text{--}50$. A naive per-frame dynamic letterbox scan mistook this tiny noise cluster for the active video window, collapsing the cropped frame to $11 \times 9$ pixels.
2. **Boundary Discretization Clamping:** With $w_{ar} = 9$, inverse bilinear coordinate clamping dropped the outer $11.1\%$ of the width and $9.1\%$ of the height, exposing the underlying book cover's right spine and bottom cave drawings.
3. **Engineering Solution:**
   - **Stream-Level Letterbox Caching (`detect_letterbox_bbox`):** In `src/warp.py`, we determine the stable active video bounding box ($Y \in [44, 316], X \in [0, 640]$) once and enforce a minimum content ratio of $0.5$, safely ignoring dark-frame compression noise.
   - **Exact Corner-to-Corner Scaling:** In `overlay_ar_frame`, the scaling matrix $S$ maps $(w_{bk}-1)/(w_{ar}-1)$ instead of $w_{bk}/w_{ar}$, ensuring $100\%$ full-bleed coverage without boundary drop-off.

![Frame 40 Before and After Comparison](comparison_frame_40.png)

*Figure: Before vs. After on Frame 40. Left: Naive per-frame letterbox trimming collapses on compression noise, leaving the right spine and bottom uncovered. Right: Stream-level letterbox caching and exact corner scaling achieve 100% full-bleed coverage (102,853 pixels).*

---

## 3. Part 2: Image Mosaics (Panorama Stitching)

### 3.1 Warping Between Image Planes (Section 2.2)
- **Forward vs. Inverse Warping:** Forward mapping ($p_{dst} = H p_{src}$) leaves holes/cracks due to discretization and non-integer target coordinates.
- **Inverse Warping:** We iterate over every pixel $(x_d, y_d)$ on the destination canvas and determine the corresponding source coordinate $(x_s, y_s) = H^{-1} [x_d, y_d, 1]^T$.
- **Bilinear Interpolation:** The sub-pixel value is interpolated from the 4 surrounding integer grid points $(x_0, y_0), (x_1, y_0), (x_0, y_1), (x_1, y_1)$:
  $$I(x_s, y_s) = (1 - \alpha)(1 - \beta) I_a + \alpha(1 - \beta) I_b + (1 - \alpha)\beta I_c + \alpha\beta I_d$$

### 3.2 Canvas Extents & Origin Translation
Warping Image 2 into Image 1's reference plane can yield negative coordinates. We determine the global bounding box over all projected corners:
$$x_{min} = \min(0, \min C'_{2, x}), \quad y_{min} = \min(0, \min C'_{2, y})$$
If $x_{min} < 0$ or $y_{min} < 0$, we apply a translation matrix $T$:
$$T = \begin{bmatrix} 1 & 0 & -x_{min} \\ 0 & 1 & -y_{min} \\ 0 & 0 & 1 \end{bmatrix}, \quad H_{warp} = T \cdot H_{2 \to 1}$$
This guarantees the entire mosaic fits without any clipping.

#### Result 1: Provided Two-Image Panorama (UT Austin Campus)
On the provided campus images (`pano_image1.jpg` and `pano_image2.jpg`), 1034 inliers out of 1091 matches were registered (94.8% inlier ratio):

![UT Austin Panorama](panorama_ut_austin.png)

#### Result 2: Custom Two-Image Panorama of Choice (Harbor Boats Benchmark)
To rigorously test the generality of our pipeline on a completely distinct, uncurated real-world scene, we evaluated our algorithm on two wide-angle photographic views of a harbor with boats (`custom_boat1.jpg` and `custom_boat2.jpg` from the OpenCV Extra benchmark dataset):
- **Feature Extraction & Matching:** SIFT extracted salient keypoints across boat masts, rigging, reflections on water, and background buildings.
- **Top 50 Matches:**

![Top 50 Boat Matches](matches_custom_boats.png)

- **Homography Estimation:** Our 4-point RANSAC analytical solver locked onto **530 robust inliers out of 566 filtered matches (93.6% inlier ratio)** with the recovered homography:
  $$H = \begin{bmatrix} 0.9021 & 0.0458 & -342.1895 \\ -0.0632 & 0.9852 & 32.7481 \\ -0.0001 & 0.0000 & 1.0000 \end{bmatrix}$$
- **Resulting Mosaic:** Custom inverse bilinear warping produced an expanded $(774 \times 1398)$ composite plane:

![Custom Boats Panorama](panorama_custom_boats.png)

*Figure: Custom 2-image panorama stitched with standard overlay (unmapped regions remaining black per Section 2.3 specifications).*

---

## 4. Section 3 (Bonus): Three-Image Panoramic Mosaic

We extended the framework to stitch 3 overlapping views (`shanghai-21.png`, `shanghai-22.png`, `shanghai-23.png`).

### Sequential vs. Center-Referenced Order
- **Sequential Stitching ($I_1 \to I_2 \to I_3$):** Image 2 is warped to Image 1, and Image 3 is warped to the composite. This causes projective distortion to compound toward the outer edges.
- **Center-Referenced Stitching ($I_2 \leftarrow I_1, I_2 \leftarrow I_3$):** Image 2 (the central view) is used as the base plane. Both left and right images are warped toward the center, which halves the maximum angular warp and preserves natural architectural proportions:

![Shanghai 3-Image Panorama](panorama_shanghai_center_ref.png)

---

## 5. Summary of Deliverables

All required files are produced in the `output/` directory:
- `matches_50.png`: Section 1.1 top 50 matches plot for book cover.
- `first_frame_ar.png`: Section 1.5 first frame AR composite.
- `ar_output.mp4`: Section 1.6 rendered full AR video.
- `panorama_ut_austin.png`: Section 2.3 two-image campus mosaic (provided dataset).
- `matches_custom_boats.png` & `panorama_custom_boats.png`: Section 2.3 two-image mosaic (custom dataset of choice).
- `panorama_shanghai_center_ref.png` & `panorama_shanghai_sequential.png`: Section 3 Bonus 3-image panoramas.
- `lab2_report.md`: Complete methodology and technical report.
