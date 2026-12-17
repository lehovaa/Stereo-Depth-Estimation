# Metric Object-Level Distance Estimation from Stereo Images

A comparison of sparse, classical, and deep learning-based stereo vision methods for metric object-level depth estimation.

**Author:** Anastasiia Lehova  
**Course:** ICS 483 – Computer Vision  
**University:** University of Hawaiʻi at Mānoa  
**Semester:** Fall 2026

## Overview

This project investigates metric depth estimation from calibrated stereo images by comparing four methods:

- **Sparse Feature Triangulation** – feature detection, matching, and geometric reconstruction
- **SAD (Sum of Absolute Differences)** – classical window-based stereo matching
- **SGBM (Semi-Global Block Matching)** – dense stereo matching with spatial consistency
- **RAFT-Stereo** – pretrained deep learning-based disparity estimation

YOLO11 instance segmentation is integrated with each method to estimate object-level depth using the median depth within detected object masks.

## Methodology

The processing pipeline consists of:

1. Stereo image acquisition and camera calibration
2. Image rectification
3. Disparity estimation
4. Metric depth reconstruction
5. Object detection and instance segmentation
6. Object-level depth estimation
7. Quantitative evaluation and visualization

Metric depth is calculated using:

$$Z = \frac{fB}{d+d_{\mathrm{offs}}}$$

where $f$ is the focal length, $B$ is the camera baseline, $d$ is the disparity, and $d_{\mathrm{offs}}$ is the disparity offset.

## Datasets

### Middlebury Stereo Benchmark

Five quarter-resolution scenes from the Middlebury Stereo Evaluation dataset are used for quantitative evaluation:

- Adirondack
- Piano
- Pipes
- Playroom
- Shelves

The dataset provides stereo images, camera calibration parameters, and ground-truth disparity maps.

[Middlebury Stereo Dataset](https://vision.middlebury.edu/stereo/)

### Real-World Dataset

Nine handheld smartphone stereo pairs were collected to evaluate the applicability of the methods to real-world images.

Camera intrinsics and pair-specific stereo geometry were estimated using a checkerboard with known physical dimensions. Seven of the nine pairs passed provisional geometric validation.

## Results

### Pixel-Level Evaluation

| Method | Depth MAE |
|---|---:|
| Sparse Triangulation | 13.82 cm |
| SAD | 40.04 cm |
| SGBM | 9.38 cm |
| **RAFT-Stereo** | **4.88 cm** |

Errors are calculated on each method's valid prediction pixels. Shared-pixel evaluation is also performed to account for differences in prediction coverage.

### Object-Level Evaluation

| Method | Objects Estimated | Depth MAE |
|---|---:|---:|
| Sparse Triangulation | 10/21 | 9.23 cm |
| SAD | 21/21 | 8.97 cm |
| SGBM | 20/21 | 1.92 cm |
| **RAFT-Stereo** | **21/21** | **0.71 cm** |

RAFT-Stereo achieved the lowest pixel-level and object-level depth errors while maintaining high prediction coverage.

## Project Structure

```text
.
├── src/
│   ├── main.py
│   ├── visualization.py
│   ├── step1_dataset.py
│   ├── step2_triangulation.py
│   ├── step3_stereo_matching.py
│   ├── step4_deep_stereo.py
│   ├── step5_evaluation.py
│   ├── step6_object_detection.py
│   ├── step7_camera_calibration.py
│   ├── step8_pair_calibration.py
│   └── step9_real_world.py
├── data/
│   ├── middlebury/
│   └── calibration/
├── third_party/
├── results_clean/
└── README.md
```

## Installation

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install numpy opencv-python matplotlib scipy torch torchvision ultralytics streamlit
```

Download the Middlebury dataset and the required pretrained RAFT-Stereo and YOLO11 segmentation weights.

## Usage

Run all benchmark experiments:

```bash
python src/main.py --step benchmark
```

Run a specific Middlebury scene:

```bash
python src/main.py --step benchmark --scene Adirondack
```

Run an individual processing step:

```bash
python src/main.py --step 3
```

Run camera and stereo pair calibration:

```bash
python src/main.py --step calibration
```

Run real-world depth estimation:

```bash
python src/main.py --step real-world
```

Run the complete pipeline:

```bash
python src/main.py --step all
```

View all available arguments:

```bash
python src/main.py --help
```

Results are saved in `results_clean/` by default.

## Evaluation Metrics

- Disparity Endpoint Error (EPE)
- Bad-2 and Bad-4 pixel percentages
- Depth Mean Absolute Error (MAE)
- Depth Root Mean Squared Error (RMSE)
- Median Absolute Depth Error
- Absolute Relative Depth Error
- Valid Prediction Coverage
- Object-Level Depth Error
- Computational Runtime

## Limitations

- Sparse triangulation provides limited prediction coverage.
- Classical stereo matching struggles with textureless and repetitive regions.
- Metric depth accuracy depends on camera calibration and rectification quality.
- Object-level estimates depend on segmentation quality.
- Real-world distance estimates are provisional due to the absence of independently measured ground-truth distances.

## Technologies

- Python
- OpenCV
- NumPy
- SciPy
- PyTorch
- RAFT-Stereo
- Ultralytics YOLO11
- Matplotlib

## References

- [Middlebury Stereo Evaluation](https://vision.middlebury.edu/stereo/)
- [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo)
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [OpenCV Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)

## Acknowledgments

Developed as a final project for ICS 483 – Computer Vision at the University of Hawaiʻi at Mānoa, Fall 2026.
