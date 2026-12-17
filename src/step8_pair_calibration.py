#This was confussing, couple useful resources i found along the way:
# https://temugeb.github.io/opencv/python/2021/02/02/stereo-camera-calibration-and-triangulation.html?
# this one more about the math: https://cseweb.ucsd.edu/classes/fa24/cse152A-a/lec7.pdf?
import cv2
import numpy as np

from step7_camera_calibration import detect_corners, reprojection_rms

# Plan:
# 1. Load camera intrinsics and resize stereo images
# 2. Detect checkerboard corners and estimate camera poses
# 3. Calc relative rotation, translation and metric baseline
# 4. Rectify stereo images and identify valid regions
# 5. Evaluate checkerboard and background alignment
# 6. Return rectified images and calibration results

def resize_intrinsics(K, original_size, long_side=1024):
    # Reduce image resolution and update focal lengths and principal point
    if long_side < 256:
        raise ValueError("Long side must be at least 256 pixels")

    scale = long_side / max(original_size)
    width, height = original_size
    new_width = round(width * scale)
    new_height = round(height * scale)
    sx = new_width / width
    sy = new_height / height

    # Account for the pixel center convention used when resizing
    transform = np.array([
        [sx, 0, (sx - 1) / 2],
        [0, sy, (sy - 1) / 2],
        [0, 0, 1]
    ])

    return transform @ K, (new_width, new_height)


def read_image(path, original_size, size, allow_resized=False):
    # Ensure the stereo photos belong to the same camera resolution
    image = cv2.imread(str(path))

    height, width = image.shape[:2]

    if (width, height) != original_size:
        raise ValueError("Unexpected image size")

    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def corners(image, pattern):
    # Detect the same checkerboard in the left and right images
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, points = detect_corners(gray, pattern)

    if not found:
        raise ValueError("Checkerboard not detected")

    return np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)


def pose(object_points, image_points, K, dist):
    # PnP finds the rotation and translation from checkerboard to camera
    image_points = np.ascontiguousarray(image_points, dtype=np.float32)
    image_points = image_points.reshape(-1, 1, 2)

    found, rvec, tvec = cv2.solvePnP(
        object_points, image_points, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not found:
            raise ValueError("Could not estimate camera pose")

    R, _ = cv2.Rodrigues(rvec)

    # Reject physically impossible poses with the checkerboard behind the camera
    camera_points = R @ object_points.T + tvec
    if np.any(camera_points[2] <= 0):
        raise ValueError("Checkerboard behind camera")

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, dist)
    rms = reprojection_rms(image_points, projected)

    return R, tvec, rms


def relative_pose(object_points, left_points, right_points, K, dist):
    # Estimate both camera poses with respect to the stationary checkerboard
    R_left, t_left, error_left = pose(object_points, left_points, K, dist)
    options = []

    # The detector may return the right checkerboard corners in reverse order
    # Try both orders and choose the solution with smaller relative rotation
    for points in [right_points, right_points[::-1].copy()]:
        R_right, t_right, error_right = pose(object_points, points, K, dist)

        # Transform coordinates from the left camera into the right camera
        R = R_right @ R_left.T
        T = t_right - R @ t_left
        angle = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))

        options.append((angle, R, T, error_left, error_right, points))

    return min(options, key=lambda item: item[0])


def rectify_points(points, K, dist, R, P):
    # Transform distorted image coordinates into rectified pixel coordinates
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    rectified = cv2.undistortPoints(points, K, dist, R=R, P=P)
    return rectified.reshape(-1, 2)


def rectify_image(image, K, dist, R, P, size):
    # Create the rectified image and mark pixels with valid source coordinates
    map_x, map_y = cv2.initUndistortRectifyMap(
        K, dist, R, P, size, cv2.CV_32FC1
    )

    height, width = image.shape[:2]
    valid = (
        (map_x >= 0) & (map_x < width - 1)
        & (map_y >= 0) & (map_y < height - 1)
    )

    rectified = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
    return rectified, valid


def background_mask(image, points):
    # Exclude the checkerboard because we want an independent geometry check
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    hull = cv2.convexHull(np.rint(points.reshape(-1, 2)).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 0)

    # Expand the excluded region around the checkerboard
    radius = max(20, round(max(image.shape[:2]) * 0.07))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.erode(mask, kernel)


def ratio_matches(matcher, desc_left, desc_right):
    # Keep distinctive SIFT matches using the Lowe ratio test
    matches = {}

    for pair in matcher.knnMatch(desc_left, desc_right, k=2):
        if len(pair) == 2:
            first, second = pair

            if first.distance < 0.70 * second.distance:
                matches[first.queryIdx] = first.trainIdx

    return matches


def background_matches(left, right, left_points, right_points):
    # SIFT is used only to check the background alignment after calibration
    sift = cv2.SIFT_create(nfeatures=3500)
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    kp_left, desc_left = sift.detectAndCompute(
        left_gray, background_mask(left, left_points)
    )
    kp_right, desc_right = sift.detectAndCompute(
        right_gray, background_mask(right, right_points)
    )

    if desc_left is None or desc_right is None:
        return np.empty((0, 2)), np.empty((0, 2))

    if min(len(desc_left), len(desc_right)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))

    # Keep matches that agree in both left-to-right and right-to-left search
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = ratio_matches(matcher, desc_left, desc_right)
    backward = ratio_matches(matcher, desc_right, desc_left)

    matched_left = []
    matched_right = []

    for i, j in forward.items():
        if backward.get(j) == i:
            matched_left.append(kp_left[i].pt)
            matched_right.append(kp_right[j].pt)

    return (
        np.array(matched_left, dtype=np.float32).reshape(-1, 2),
        np.array(matched_right, dtype=np.float32).reshape(-1, 2)
    )


def inside_image(points, size):
    # Check that rectified feature coordinates fall inside the image
    width, height = size
    x, y = points.T

    return np.isfinite(points).all(axis=1) & (
        (x >= 0) & (x < width) & (y >= 0) & (y < height)
    )


def check_pair(P2, baseline, angle, error_left, error_right,
               board_error, background_count, median_error, p90_error, positive):
    # These thresholds identify provisional candidates, not verified metric accuracy
    reasons = []

    if not (abs(P2[0, 3]) > abs(P2[1, 3]) and P2[0, 3] < 0):
        reasons.append("not horizontal positive disparity")

    if not (30 <= baseline <= 250 and angle < 25):
        reasons.append("unexpected pose")

    if not (np.isfinite(error_left) and np.isfinite(error_right)
            and max(error_left, error_right) <= 2):
        reasons.append("board PnP RMS")

    if not (np.isfinite(board_error).all() and np.mean(board_error) <= 2):
        reasons.append("board vertical alignment")

    if background_count < 25:
        reasons.append("too few background matches")

    if not (median_error <= 3 and p90_error <= 10 and positive >= 0.90):
        reasons.append("background alignment")

    return reasons


def calibrate_pair(left, right, K, dist, object_points, pattern,
                   size, square_mm, key):
    # Step 1: Estimate the individual stereo baseline and relative orientation
    left_points = corners(left, pattern)
    right_points = corners(right, pattern)

    angle, R, T, error_left, error_right, right_points = relative_pose(
        object_points, left_points, right_points, K, dist
    )

    # Baseline is the Euclidean length of the translation in millimeters
    baseline = float(np.linalg.norm(T))

    # Step 2: Compute the geometry for horizontal rectification
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K, dist, K, dist, size, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1
    )

    # Step 3: Measure vertical disagreement of the rectified board corners
    board_left = rectify_points(left_points, K, dist, R1, P1)
    board_right = rectify_points(right_points, K, dist, R2, P2)
    board_error = np.abs(board_left[:, 1] - board_right[:, 1])

    # Step 4: Independently check the alignment of background features
    p, q = background_matches(left, right, left_points, right_points)

    if len(p) > 0:
        p = rectify_points(p, K, dist, R1, P1)
        q = rectify_points(q, K, dist, R2, P2)
        valid = inside_image(p, size) & inside_image(q, size)
        p, q = p[valid], q[valid]

    vertical_error = np.abs(p[:, 1] - q[:, 1])
    median_error = np.nan
    p90_error = np.nan
    positive = np.nan

    if len(vertical_error) > 0:
        median_error = float(np.median(vertical_error))
        p90_error = float(np.percentile(vertical_error, 90))
        positive = float(np.mean(p[:, 0] > q[:, 0]))

    # Step 5: Reject pairs with unreliable geometry
    reasons = check_pair(
        P2, baseline, angle, error_left, error_right, board_error,
        len(vertical_error), median_error, p90_error, positive
    )

    accepted = len(reasons) == 0
    status = "candidate" if accepted else "review"

    # Step 6: Rectify images and identify valid pixels for depth estimation
    left_rect, left_valid = rectify_image(left, K, dist, R1, P1, size)
    right_rect, right_valid = rectify_image(right, K, dist, R2, P2, size)

    # Need those for my funcs
    parameters = {
        "K": K, "dist": dist, "R": R, "T": T,
        "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
        "baseline_mm": baseline,
        "square_size_mm": square_mm,
        "image_size": np.array(size),
        "checkerboard": np.array(pattern),
        "accepted": accepted,
        "status": status,
        "left_pnp_rms_px": error_left,
        "right_pnp_rms_px": error_right,
        "board_mean_vertical_px": float(board_error.mean()),
        "background_median_vertical_px": median_error,
        "background_p90_vertical_px": p90_error
    }

    record = {
        "pair": key,
        "status": status,
        "reason": "; ".join(reasons),
        "baseline_mm": baseline,
        "rotation_deg": angle,
        "left_pnp_rms_px": error_left,
        "right_pnp_rms_px": error_right,
        "board_mean_vertical_px": float(board_error.mean()),
        "background_matches": len(vertical_error),
        "background_median_vertical_px": median_error,
        "background_p90_vertical_px": p90_error,
        "positive_disparity_fraction": positive,
        "rectified_focal_px": float(P1[0, 0])
    }

    return record, parameters, left_rect, right_rect, left_valid, right_valid
