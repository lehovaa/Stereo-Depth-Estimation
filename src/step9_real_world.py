#overal pipeline: https://learnopencv.com/depth-perception-using-stereo-camera-python-c/
import cv2
import numpy as np

from step2_triangulation import (
    harris_response,
    extract_descriptors,
    triangulate_points,
    reprojection_error
)

# Plan:
# 1. Determine the disparity search range from calibrated camera geometry
# 2. Adapt triangulation and SAD to valid rectified image regions
# 3. Filter invalid disparity predictions from all methods
# 4. Convert valid disparities into metric depth

def erode(mask, size):
    # Remove border pixels so all pixels in a matching patch are valid
    kernel = np.ones((size, size), dtype=np.uint8)

    # erode explained: https://docs.opencv.org/4.13.0/d9/d61/tutorial_py_morphological_ops.html?
    return cv2.erode(
        mask.astype(np.uint8), kernel,
        borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)


def filter_disparity(disparity, lv, rv, max_disp, patch=1):
    # Reject predictions from black borders introduced during rectification
    disparity = np.array(disparity, dtype=np.float32, copy=True)

    if patch > 1:
        lv = erode(lv, patch)
        rv = erode(rv, patch)

    y, x = np.indices(disparity.shape)
    valid = lv & np.isfinite(disparity) & (disparity >= 1) & (disparity < max_disp)

    # The corresponding right coordinate is x_right = x_left - disparity
    x_right = x - np.where(valid, disparity, 0)
    width = disparity.shape[1]
    valid &= (x_right >= 0) & (x_right <= width - 1)

    # Subpixel disparities must have valid neighbors on both sides
    x_right = np.clip(x_right, 0, width - 1)
    lo = np.floor(x_right).astype(int)
    hi = np.ceil(x_right).astype(int)
    valid &= rv[y, lo] & rv[y, hi]

    disparity[~valid] = np.nan
    return disparity


def depth_from_disparity(disparity, f, baseline_mm):
    # Z = fB / d for rectified cameras with zero disparity offset
    depth = np.full(disparity.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(disparity) & (disparity > 0)

    # Divide by 1000 to convert millimeters into meters
    depth[valid] = f * baseline_mm / (1000 * disparity[valid])
    return depth


def disparity_range(f, baseline_mm, width, min_depth=0.30):

    max_disp = int(np.ceil(f * baseline_mm / (1000 * min_depth))) + 1

    # SGBM needs a search range divisible by 16 that fits the image width
    limit = ((width - 16) // 16) * 16
    max_disp = min(max_disp, limit)

    if max_disp < 2:
        raise ValueError("Disparity range too small")

    return max_disp


def features(image, mask):
    # Reuse Harris corner detection from Step 2
    response = harris_response(image)

    # Restrict features to valid rectified image neighborhoods
    usable = erode(mask, 15)
    peak = np.max(response[usable]) if usable.any() else 0
    local_max = cv2.dilate(response, np.ones((5, 5), dtype=np.uint8))

    corners = (
        usable & (response > 0.01 * peak)
        & (response > 0) & (response == local_max)
    )

    y, x = np.where(corners)
    points = np.column_stack((x, y))

    # Reuse the normalized 9 by 9 patch descriptors from Step 2
    points, descriptors = extract_descriptors(image, points, patch_size=9)
    return points.astype(float), descriptors


def sparse_triangulation(left, right, lv, rv, P1, P2, max_disp):
    # Restrict feature matching using calibrated epipolar geometry instead of RANSAC
    points_left, desc_left = features(left, lv)
    points_right, desc_right = features(right, rv)

    disparity = np.full(left.shape, np.nan, dtype=np.float32)
    depth = disparity.copy()
    matches = []

    for i, (x, y) in enumerate(points_left):
        # Look for matches near the same image row and in the disparity range
        d = x - points_right[:, 0]
        candidates = np.flatnonzero(
            (np.abs(points_right[:, 1] - y) <= 3)
            & (d >= 1) & (d < max_disp)
        )

        if len(candidates) < 2:
            continue

        # Compare normalized descriptors and apply the same Lowe ratio test
        distances = np.linalg.norm(desc_right[candidates] - desc_left[i], axis=1)
        first, second = np.argsort(distances)[:2]

        if distances[second] > 0 and distances[first] / distances[second] < 0.75:
            matches.append((float(distances[first]), i, int(candidates[first])))

    used_right = set()

    # Start with the best matches and prevent repeated right-image features
    for _, i, j in sorted(matches):
        if j in used_right:
            continue

        left_point = points_left[i:i + 1]
        right_point = points_right[j:j + 1]

        # Reuse linear DLT triangulation and reprojection checks from Step 2
        point_3d = triangulate_points(P1, P2, left_point, right_point)

        if not np.isfinite(point_3d).all() or point_3d[0, 2] <= 0:
            continue

        error_left = reprojection_error(P1, point_3d, left_point)[0]
        error_right = reprojection_error(P2, point_3d, right_point)[0]

        if max(error_left, error_right) > 2:
            continue

        x, y = left_point[0].astype(int)
        disparity[y, x] = left_point[0, 0] - right_point[0, 0]
        depth[y, x] = point_3d[0, 2] / 1000
        used_right.add(j)

    return disparity, depth


def masked_sad(left, right, lv, rv, max_disp, block_size=9):
    # Same SAD formula as Step 3 but exclude invalid rectification patches
    left = left.astype(np.float32)
    right = right.astype(np.float32)

    lv = erode(lv, block_size)
    rv = erode(rv, block_size)

    best_cost = np.full(left.shape, np.inf, dtype=np.float32)
    disparity = np.full(left.shape, np.nan, dtype=np.float32)

    # Real-world matching uses positive disparities only
    for d in range(1, max_disp):
        difference = np.zeros(left.shape, dtype=np.float32)
        difference[:, d:] = np.abs(left[:, d:] - right[:, :-d])

        cost = cv2.boxFilter(
            difference, -1, (block_size, block_size), normalize=False
        )

        # Both matching patches must contain only valid rectified pixels
        valid = np.zeros(left.shape, dtype=bool)
        valid[:, d:] = lv[:, d:] & rv[:, :-d]

        better = valid & (cost < best_cost)
        best_cost[better] = cost[better]
        disparity[better] = d

    return disparity