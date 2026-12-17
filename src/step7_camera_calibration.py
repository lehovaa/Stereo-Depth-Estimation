# Very nice tutorial: https://docs.opencv.org/4.13.0/dc/dbb/tutorial_py_calibration.html?

import cv2
import numpy as np
from pathlib import Path

# My checkerboard has 11 by 8 squares and 10 by 7 internal corners
CHECKERBOARD = (10, 7)
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}

# Plan:
# 1. Define the physical checkerboard coordinates and detect image corners
# 2. Collect corresponding 3D and 2D calibration points
# 3. Estimate camera intrinsics and distortion coefficients
# 4. Calc reprojection errors
# 5. Return calibration parameters for Step 8


def make_object_points(square_mm, pattern=CHECKERBOARD):
    # Describe the physical checkerboard corners in millimeters
    # All corners have Z = 0 because the checkerboard is flat
    cols, rows = pattern
    points = np.zeros((cols * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return points * square_mm


def detect_corners(gray, pattern=CHECKERBOARD):
    # Locate the checkerboard intersections in the 2D image
    return cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
    )


def collect_calibration_points(images_dir, square_mm, orientation, exclude=()):
    # Collect corresponding physical 3D points and detected 2D points
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("Square size must be positive")

    if orientation not in ["landscape", "portrait"]:
        raise ValueError("Choose landscape or portrait")

    template = make_object_points(square_mm)
    object_points = []
    image_points = []
    used_files = []
    records = []
    image_size = None

    for path in sorted(Path(images_dir).iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if path.name in exclude or path.stem in exclude:
            records.append([path.name, "excluded", ""])
            continue

        image = cv2.imread(str(path))
        if image is None:
            records.append([path.name, "unreadable", ""])
            continue

        # Use one orientation and resolution for a single camera model
        height, width = image.shape[:2]
        current_orientation = "landscape" if width > height else "portrait"

        if current_orientation != orientation:
            records.append([path.name, "other_orientation", ""])
            continue

        if image_size is not None and image_size != (width, height):
            records.append([path.name, "different_resolution", ""])
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = detect_corners(gray)

        if not found:
            records.append([path.name, "not_detected", ""])
            continue

        image_size = (width, height)
        object_points.append(template.copy())
        image_points.append(corners)
        used_files.append(path)
        records.append([path.name, "used", ""])

    # At least five detected views are required but 15 to 25 better
    if len(used_files) < 5:
        raise ValueError("Need at least five usable calibration images")

    return object_points, image_points, image_size, used_files, records


def calibrate_camera(object_points, image_points, image_size):
    # Estimate K, lens distortion and board poses using OpenCV
    # K contains focal lengths fx and fy and principal point cx and cy
    # RMS measures the global reprojection error in pixels
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    return rms, K, dist, rvecs, tvecs


def reprojection_rms(observed, projected):
    # Compare corresponding observed and reprojected 2D corners
    observed = np.asarray(observed, dtype=float).reshape(-1, 2)
    projected = np.asarray(projected, dtype=float).reshape(-1, 2)

    if observed.shape != projected.shape or len(observed) == 0:
        raise ValueError("Mismatched reprojection point counts")

    difference = observed - projected

    # RMS = sqrt(mean squared Euclidean pixel distance)
    return np.sqrt(np.mean(np.sum(difference ** 2, axis=1)))


def reprojection_errors(object_points, image_points, K, dist, rvecs, tvecs):
    # Calculate the reprojection RMS separately for each calibration image
    errors = []

    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        errors.append(reprojection_rms(img, projected))

    return np.array(errors)
