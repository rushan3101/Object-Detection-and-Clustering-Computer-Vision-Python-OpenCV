# Classical Object Detection and Grouping

A classical computer vision system that detects individual objects in images with plain backgrounds and groups visually similar instances under the same object name.

The project uses traditional image processing, watershed segmentation, feature extraction, and hierarchical clustering to identify and group objects — without pretrained models, labelled datasets, or reference images.

## Results Gallery

The following examples show the input images and their corresponding detection results.

### Example 1

| Input Image | Detection Result |
|---|---|
| ![Input 1](images/image.png) | ![Result 1](outputs/result_image.png) |

### Example 2

| Input Image | Detection Result |
|---|---|
| ![Input 2](images/image2.png) | ![Result 2](outputs/result_image2.png) |

### Example 3

| Input Image | Detection Result |
|---|---|
| ![Input 3](images/image3.png) | ![Result 3](outputs/result_image3.png) |

### Example 4

| Input Image | Detection Result |
|---|---|
| ![Input 4](images/image4.png) | ![Result 4](outputs/result_image4.png) |

## Features

- **Background Segmentation:** Estimates background colour from image borders and separates foreground objects using Lab colour differences and Otsu thresholding.
- **Morphological Processing:** Removes noise, fills small holes, and refines object masks.
- **Instance Separation:** Uses distance transforms, morphological reconstruction, and watershed segmentation to separate connected objects.
- **Feature Extraction:** Extracts HSV colour histograms, geometric shape descriptors, area, aspect ratio, solidity, and texture information.
- **Object Grouping:** Uses hierarchical clustering and feature similarity to assign the same name to visually similar instances.
- **Visualisation:** Draws object contours, bounding boxes, and assigned object names.
- **Batch Processing:** Processes multiple images and saves annotated results automatically.

## How It Works

The detection pipeline consists of the following stages:

1. **Image Preprocessing:** Resizes and smooths the input image while preserving important object boundaries.
2. **Foreground Extraction:** Estimates background colour from image borders and generates a foreground mask using colour differences in Lab space.
3. **Mask Refinement:** Applies morphological opening and closing, hole filling, and noise removal.
4. **Object Separation:** Uses distance-transform-based centre detection and watershed segmentation to split connected foreground regions into individual instances.
5. **Feature Extraction:** Computes colour histograms in HSV space, geometric shape descriptors, object area, and texture information.
6. **Similarity Calculation:** Compares extracted features using colour, shape, size, and texture similarity.
7. **Hierarchical Grouping:** Groups visually similar instances and assigns shared object identifiers such as `object1`, `object2`, etc.
8. **Result Generation:** Draws contours and bounding boxes around detected instances and saves annotated images.

## Project Structure

```text
Classical-Object-Detection-and-Grouping/
│
├── images/
│   ├── image.png
│   ├── image2.png
│   ├── image3.png
│   └── image4.png
│
├── notebooks/
│   └── object_detection.ipynb
│
├── outputs/
│   ├── result_image.png
│   ├── result_image2.png
│   ├── result_image3.png
│   └── result_image4.png
│
├── object_detection.py
├── README.md
├── pyproject.toml
└── uv.lock
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Classical-Object-Detection-and-Grouping.git
cd Classical-Object-Detection-and-Grouping
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install opencv-python numpy matplotlib
```

## Usage

1. Place input images inside the `images/` directory.
2. Run the detection script:

```bash
python object_detection.py
```

3. The script processes all supported images.
4. Annotated images are automatically saved inside `outputs/`.

Supported formats:

- JPG / JPEG
- PNG
- BMP
- WEBP

## Configuration

The following parameters can be adjusted in `object_detection.py`:

| Parameter | Description |
|---|---|
| `WORK_WIDTH` | Processing image width |
| `MIN_AREA_FRAC` | Minimum object area relative to image size |
| `SAME_OBJECT` | Similarity threshold for grouping objects |
| `SHARED_NAMES` | Reuse object names across multiple images |
| `SHOW_RESULTS` | Display annotated results during execution |

## Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Lab and HSV Colour Spaces
- Otsu Thresholding
- Morphological Operations
- Distance Transform
- Watershed Segmentation
- Feature Extraction
- Hierarchical Clustering

## Limitations

- Designed primarily for objects placed against relatively plain backgrounds.
- Performance depends on background contrast, lighting, and object separation.
- Significant overlap or similar object boundaries can make instance separation difficult.
- Similarity-based grouping depends on the selected feature threshold and extracted visual characteristics.

## Constraints

This implementation uses classical computer vision techniques only:

- No YOLO or other pretrained object detectors.
- No pretrained segmentation models.
- No labelled training datasets.
- No reference images or manually supplied object templates.

The objective is to demonstrate foreground segmentation, instance separation, feature extraction, and similarity-based object grouping using traditional computer vision.
