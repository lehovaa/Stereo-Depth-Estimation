import cv2
import numpy as np

from myImageGradient import myImageGradient
from myHarrisResponse import myHarrisResponse
from myHarrisCorners import myHarrisCorners


# Reused from Assignment 2
def harris_response(image, k=0.04):
    Ix, Iy = myImageGradient(image)
    R = myHarrisResponse(Ix, Iy, sigma=1.0, k=k)[0]
    return R


def non_maximum_suppression(R, alpha=0.01, window_size=5):
    return myHarrisCorners(R, alpha, window_size)


# Feature detection + matching
def extract_descriptors(image, points, patch_size=9):
    # Represent each corner by a normalized grayscale patch
    image = image.astype(np.float32) / 255.0
    height, width = image.shape
    radius = patch_size // 2
    valid_points = []
    descriptors = []

    for x, y in points:
        x, y = int(x), int(y)

        # Reject corners too close to the image boundary for a complete patch
        if x < radius or y < radius or x >= width - radius or y >= height - radius:
            continue

        patch = image[y-radius:y+radius+1, x-radius:x+radius+1].flatten()
        std = patch.std()

        if std == 0:
            continue

        # Normalize each patch: descriptor = (patch - mean) / std
        descriptors.append((patch - patch.mean()) / std)
        valid_points.append((x, y))

    return (
        np.asarray(valid_points, dtype=int).reshape(-1, 2),
        np.asarray(descriptors, dtype=np.float32).reshape(-1, patch_size ** 2)
    )


def match_descriptors(desc_left, desc_right, ratio=0.75):
    # Reject bad matches using the nearest or second-nearest distance ratio
    matches = []

    if len(desc_right) < 2:
        return np.empty((0, 2), dtype=int)

    #enumerate give index and value
    for i, descriptor in enumerate(desc_left):
        # linalg - calc the Euclidean distance
        distances = np.linalg.norm(desc_right - descriptor, axis=1)
        first, second = np.argsort(distances)[:2] # - this line return index of 2 closest ones

        if distances[second] > 0 and distances[first] < ratio * distances[second]:
            matches.append((i, first))

    #asarray - list into np.array
    return np.asarray(matches, dtype=int).reshape(-1, 2)


# Fundamental matrix & RANSAC part
def normalize_points(points):
    # Translate the centroid to the origin and scale the mean radius to sqrt(2)
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    shifted = points - center
    mean_distance = np.mean(np.linalg.norm(shifted, axis=1))

    if mean_distance == 0:
        raise ValueError("Cannot normalize coincident points.")

    scale = np.sqrt(2) / mean_distance

    T = np.array([
        [scale, 0, -scale * center[0]],
        [0, scale, -scale * center[1]],
        [0, 0, 1]
    ])

    homo = np.column_stack((points, np.ones(len(points))))
    normalized = (T @ homo.T).T
    #from homo to regular x,y
    return normalized[:, :2], T


def compute_fundamental_matrix(points_left, points_right):
    # Normalized eight-point algorithm: x_right^T F x_left = 0
    if len(points_left) < 8 or len(points_left) != len(points_right):
        raise ValueError("At least eight paired points are required.")

    left, T_left = normalize_points(points_left)
    right, T_right = normalize_points(points_right)

    x, y = left.T
    u, v = right.T

    # Each correspondence supplies one linear equation in the nine entries of F
    A = np.column_stack((u*x, u*y, u, v*x, v*y, v, x, y, np.ones(len(x))))

    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Degenerate correspondences.")

    # Solve A f = 0 with SVD. For eight points, keep the full right basis
    #_ means that we ignore it, bc we only need Vt but svd returns 3 values so:
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    # A valid fundamental matrix has rank 2
    U, S, Vt = np.linalg.svd(F)
    S[-1] = 0
    F = U @ np.diag(S) @ Vt

    # Transform F back to the original pixel coordinates
    F = T_right.T @ F @ T_left
    return F / np.linalg.norm(F)


def sampson_distance(F, points_left, points_right):
    # Approximate squared geometric error of each epipolar correspondence
    left = np.column_stack((points_left, np.ones(len(points_left))))
    right = np.column_stack((points_right, np.ones(len(points_right))))

    F_left = (F @ left.T).T
    Ft_right = (F.T @ right.T).T

    numerator = np.sum(right * F_left, axis=1) ** 2
    denominator = (
        F_left[:, 0] ** 2 + F_left[:, 1] ** 2
        + Ft_right[:, 0] ** 2 + Ft_right[:, 1] ** 2
    )

    distance = np.full(len(left), np.inf)
    valid = denominator > 1e-15
    distance[valid] = numerator[valid] / denominator[valid]
    return distance


def ransac_fundamental(points_left, points_right, iterations=2000, threshold=1.5):
    # Randomly sample eight correspondences and keep the model with most inliers
    points_left = np.asarray(points_left, dtype=float)
    points_right = np.asarray(points_right, dtype=float)
    n = len(points_left)
    best_inliers = np.zeros(n, dtype=bool)
    best_F = None

    if n < 8:
        return best_F, best_inliers

    rng = np.random.default_rng(42)

    for _ in range(iterations):
        sample = rng.choice(n, size=8, replace=False)

        try:
            F = compute_fundamental_matrix(points_left[sample], points_right[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue

        # Sampson distance is squared, so the pixel threshold must be squared as well
        inliers = sampson_distance(F, points_left, points_right) < threshold ** 2

        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            best_F = F

    # Re-estimate the fundamental matrix using all the selected inliers
    if best_inliers.sum() >= 8:
        try:
            refined = compute_fundamental_matrix(
                points_left[best_inliers], points_right[best_inliers]
            )
            refined_inliers = sampson_distance(
                refined, points_left, points_right
            ) < threshold ** 2
            if refined_inliers.sum() >= 8:
                best_F, best_inliers = refined, refined_inliers
        except (ValueError, np.linalg.LinAlgError):
            pass

    return best_F, best_inliers




#Calibrated 
def build_projection_matrices(calibration):
    # Middlebury provides cameras and a baseline in millimeters
    # P = K [R | t]. The left camera defines the coordinate system
    K1 = np.asarray(calibration["cam0"], dtype=float)
    K2 = np.asarray(calibration["cam1"], dtype=float)
    B = float(calibration["baseline"])

    P1 = K1 @ np.column_stack((np.eye(3), np.zeros(3)))
    P2 = K2 @ np.column_stack((np.eye(3), [-B, 0, 0]))
    return P1, P2


def triangulate_points(P1, P2, points_left, points_right):
    # Linear DLT triangulation: solve A X = 0 for each matched image point
    points_3d = np.full((len(points_left), 3), np.nan)

    for i, ((x, y), (u, v)) in enumerate(zip(points_left, points_right)):
        A = np.stack([
            x * P1[2] - P1[0],
            y * P1[2] - P1[1],
            u * P2[2] - P2[0],
            v * P2[2] - P2[1]
        ])

        # Explanation if forgot in fundamnetal matrix func above
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]

        # Convert homo coordinates to Euclidean 3D coordinates
        if abs(X[3]) != 0:
            points_3d[i] = X[:3] / X[3]

    return points_3d


def reprojection_error(P, points_3d, points_2d):
    # Project reconstructed points into the image and measure pixel error
    X = np.column_stack((points_3d, np.ones(len(points_3d))))
    projected = (P @ X.T).T

    errors = np.full(len(X), np.inf)
    valid = np.isfinite(projected).all(axis=1) & (projected[:, 2] > 0)
    xy = projected[valid, :2] / projected[valid, 2:3]
    errors[valid] = np.linalg.norm(xy - points_2d[valid], axis=1)
    return errors


def avengers_assemble(left, right, calibration):
    response_left = harris_response(left)
    response_right = harris_response(right)

    points_left, desc_left = extract_descriptors(
        left, non_maximum_suppression(response_left)
    )
    points_right, desc_right = extract_descriptors(
        right, non_maximum_suppression(response_right)
    )

    matches = match_descriptors(desc_left, desc_right)
    matched_left = points_left[matches[:, 0]]
    matched_right = points_right[matches[:, 1]]

    #returns fund matrix and inliers, only need inliers for this one 
    _, inliers = ransac_fundamental(matched_left, matched_right)
    matched_left = matched_left[inliers]
    matched_right = matched_right[inliers]

    # Use the supplied metric geometry
    P1, P2 = build_projection_matrices(calibration)
    points_3d = triangulate_points(P1, P2, matched_left, matched_right)

    error_left = reprojection_error(P1, points_3d, matched_left)
    error_right = reprojection_error(P2, points_3d, matched_right)

    # Keep points with positive depth and at most two pixels of error
    valid = (
        np.isfinite(points_3d).all(axis=1) & (points_3d[:, 2] > 0)
        & (error_left <= 2) & (error_right <= 2)
    )

    points_3d = points_3d[valid]
    matched_left = matched_left[valid]
    matched_right = matched_right[valid]

    # Store sparse results at their left-image pixel positions
    disparity = np.full(left.shape, np.nan)
    depth = np.full(left.shape, np.nan)

    x, y = matched_left.T
    disparity[y, x] = x - matched_right[:, 0]
    depth[y, x] = points_3d[:, 2] / 1000.0

    return disparity, depth, points_3d
