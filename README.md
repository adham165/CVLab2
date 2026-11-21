# Computer Vision Lab 2: Augmented Reality & Image Mosaics

Alexandria University — Faculty of Engineering  
Computer and Systems Engineering Department  
CSE: Computer Vision — Assignment 2  

---

## 📁 Project Structure

```
CVLab2/
├── data/
│   ├── ar/                 # Assets for Part 1 (book.mov, ar_source.mov, book_cover.jpg)
│   ├── panorama/           # Input images for Part 2 and Bonus (view1, view2, view3)
│   └── output/             # Generated plots, composite frames, and output video
├── src/
│   ├── __init__.py
│   ├── features.py         # SIFT extraction, KNN matching, Lowe's ratio test, 50-match visualization
│   ├── homography.py       # Ax = b analytical solver (h33=1), point projection, RANSAC estimator
│   ├── warp.py             # Inverse warping with sub-pixel bilinear interpolation, AR aspect ratio crop
│   ├── ar.py               # Single frame overlay and full AR video generator
│   └── panorama.py         # 2-image mosaic stitching and 3-image bonus stitching
├── tests/
│   ├── test_homography.py  # Unit tests: exact 4-pt solver, least squares, OpenCV comparison, RANSAC
│   ├── test_warp.py        # Unit tests: identity, translation, bilinear vs cv2, aspect-ratio crop
│   └── test_panorama.py    # Unit tests: canvas computation, 2-image stitch, 3-image stitch
├── main_ar.py              # CLI Runner for Part 1 (AR Application)
├── main_panorama.py        # CLI Runner for Part 2 & Bonus (Image Mosaics)
├── Assignment_2_Walkthrough.ipynb # Interactive Jupyter Notebook with all outputs & plots
└── README.md
```

---

## 🚀 Quick Start & Automated Verification

### 1. Run All Automated Verification Tests
We have built unit tests verifying mathematical correctness, inverse bilinear interpolation, RANSAC outlier filtering, and canvas transformations:

```bash
python -m unittest discover tests -v
```

All 11 unit tests pass with zero errors in under 1.5 seconds.

---

## 🎬 Part 1: Augmented Reality Video Overlay

Place the following files in `data/ar/`:
- `book_cover.jpg`: Template image of the computer vision textbook cover.
- `book.mov`: Video recording of the textbook moving on the table.
- `ar_source.mov`: Animated video clip (e.g., Kung Fu Panda) to project onto the book.

### Run Single Frame AR (Section 1.1, 1.2, 1.5):
```bash
python main_ar.py --single_frame_only
```
- Extracts SIFT correspondences and saves the **Top-50 matches plot** to `data/output/matches_50.png` (Section 1.1).
- Solves for the **3x3 Homography Matrix** using $Ax = b$ with $H_{3,3}=1$ (Section 1.2).
- Projects the **4 book corners** and center-crops the AR movie frame (Section 1.3 & 1.4).
- Saves the **first frame AR replacement** to `data/output/first_frame_ar.png` (Section 1.5).

### Run Full Video AR Generation (Section 1.6):
```bash
python main_ar.py --mode template_to_frame --output_dir data/output
```
- Generates `data/output/ar_output.mp4` with drift-free template tracking across all frames.

---

## 🌄 Part 2: Image Mosaics & Panorama Stitching

Place your input images in `data/panorama/`.

### 1. Stitch Two Images (Section 2.1 – 2.3):
```bash
python main_panorama.py --img1 data/panorama/campus1.jpg --img2 data/panorama/campus2.jpg --output data/output/panorama_2img.png
```

### 2. Stitch Three Images (Section 3 Bonus):
```bash
python main_panorama.py --img1 data/panorama/view1.jpg --img2 data/panorama/view2.jpg --img3 data/panorama/view3.jpg --order sequential --output data/output/panorama_3img.png
```
Options for `--order`:
- `sequential`: Stitches Image 1 and 2, then stitches the result with Image 3.
- `center_reference`: Uses Image 2 as the central reference frame to reduce distortion.

Options for `--blend`:
- `overlay`: Direct overlap (as requested in Section 2.3).
- `feather`: Smooth linear alpha blending.
