# Book cover AR and panoramas

Two projects built on one idea: find the same points in two pictures, and work out how to bend one to fit the other.

## A film playing on a book

The program follows a book through a video and plays another video on its cover.

![The film on the book cover](output/first_frame_ar.png)

## Panoramas

It joins two or three overlapping photos into one wide picture.

![Two photos joined](output/panorama_ut_austin_blended.png)

With three photos, starting from the middle one gives less stretching at the edges than going left to right.

OpenCV finds the matching points. We wrote the rest: working out the bend, ignoring wrong matches, and redrawing the picture.

## Run it

```bash
pip install numpy opencv-python matplotlib
python main_ar.py --book_video assignment_2_materials/book.mov --ar_video assignment_2_materials/ar_source.mov --book_cover assignment_2_materials/cv_cover.jpg --output_dir output
python main_panorama.py --img1 assignment_2_materials/pano_image1.jpg --img2 assignment_2_materials/pano_image2.jpg --blend feather --output output/panorama.png
```

Add `--single_frame_only` to the first one to try a single frame. `python -m unittest discover tests` runs the 12 tests.

## Made by

Adham Anas and Badr Elsayed, for a computer vision course at Alexandria University.
