#YOLO tutorial: https://www.youtube.com/watch?v=o4Zd-IeMlSY
import numpy as np

from step5_evaluation import METHODS

CONFIDENCE = 0.25
MIN_PIXELS = 5

# Plan:
# 1. Detect and segment objects using pretrained YOLO
# 2. Estimate median depth within each object mask
# 3. Compare predicted object depths against ground truth
# 4. Summarize object-level errors, availability and coverage


def detect_objects(model, image, device="cpu"):
    # Use pretrained YOLO instance segmentation on the left color image
    # Retina masks have the same dimensions as the original image
    result = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=640,
        retina_masks=True,
        device=device,
        verbose=False
    )[0]

    objects = []

    if result.masks is None or result.boxes is None:
        return objects

    # Move the model outputs to the CPU and convert them into NumPy arrays
    masks = result.masks.data.cpu().numpy()
    boxes = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()

    # Each object must have a mask at the original image resolution
    if masks.shape[1:] != image.shape[:2]:
        raise ValueError("Object masks and image have different dimensions.")

    if len(masks) != len(boxes):
        raise ValueError("Object mask and box counts do not match.")

    for i in range(len(boxes)):
        # Convert the segmentation mask into True/False pixel values
        mask = masks[i] > 0.5

        if not np.any(mask):
            continue

        # Store the information needed for estimating and displaying object depth
        objects.append({
            "id": i + 1,
            "label": result.names[classes[i]],
            "confidence": float(confidences[i]),
            "box": boxes[i].tolist(),
            "mask": mask
        })

    return objects


def valid_depth(depth):
    # Exclude missing, infinite and nonpositive depth values
    return np.isfinite(depth) & (depth > 0)


def estimate_object_depth(depth, mask, min_pixels=MIN_PIXELS):
    # The mask must correspond to the same pixels as the depth map
    if depth.shape != mask.shape:
        raise ValueError("Depth map and object mask have different dimensions.")

    # Select only valid depths inside the detected object
    valid = mask & valid_depth(depth)
    values = depth[valid]

    count = len(values)
    area = int(mask.sum())

    # Coverage - percentage of object pixels with a valid depth prediction
    coverage = 0.0
    if area > 0:
        coverage = 100 * count / area

    # Do not report an object distance from fewer than five valid pixels
    if count < min_pixels:
        return np.nan, count, coverage

    # Median depth is less sensitive to extreme values than mean depth
    distance = float(np.median(values))
    return distance, count, coverage


def evaluate_object(scene, obj, gt_depth, predictions):
    mask = obj["mask"]

    # Reference depth - median GT depth within the same detected object mask.
    reference, gt_count, gt_coverage = estimate_object_depth(gt_depth, mask)
    rows = []

    for method, depth in predictions.items():
        # Estimate object depth from predictions alone, without using GT
        estimate, count, coverage = estimate_object_depth(depth, mask)

        # Absolute object depth error in centimeters
        error = 100 * abs(estimate - reference)

        # Additional comparison using pixels valid in both prediction and GT
        shared = mask & valid_depth(depth) & valid_depth(gt_depth)
        paired_estimate, shared_count, _ = estimate_object_depth(depth, shared)
        paired_reference, _, _ = estimate_object_depth(gt_depth, shared)
        paired_error = 100 * abs(paired_estimate - paired_reference)

        rows.append({
            "scene": scene,
            "object_id": obj["id"],
            "label": obj["label"],
            "confidence": obj["confidence"],
            "method": method,
            "mask_pixels": int(mask.sum()),
            "valid_prediction_pixels": count,
            "object_coverage_pct": coverage,
            "gt_valid_pixels": gt_count,
            "gt_coverage_pct": gt_coverage,
            "predicted_depth_m": estimate,
            "reference_depth_m": reference,
            "absolute_error_cm": error,
            "shared_pixels": shared_count,
            "paired_predicted_depth_m": paired_estimate,
            "paired_reference_depth_m": paired_reference,
            "paired_absolute_error_cm": paired_error
        })

    return rows


def summarize(rows):
    # Identify objects with a valid error measurement from all four methods
    evaluated_methods = {}

    for row in rows:
        key = (row["scene"], row["object_id"])

        if key not in evaluated_methods:
            evaluated_methods[key] = set()

        if np.isfinite(row["absolute_error_cm"]):
            evaluated_methods[key].add(row["method"])

    common_objects = set()

    for key, methods in evaluated_methods.items():
        if methods == set(METHODS):
            common_objects.add(key)

    summary = []

    # Calculate separate results for each method, weighting each object equally
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]

        estimates = []
        errors = []
        paired_errors = []
        common_errors = []
        coverages = []

        for row in group:
            if np.isfinite(row["predicted_depth_m"]):
                estimates.append(row["predicted_depth_m"])

            error = row["absolute_error_cm"]
            if np.isfinite(error):
                errors.append(error)

            paired_error = row["paired_absolute_error_cm"]
            if np.isfinite(paired_error):
                paired_errors.append(paired_error)

            key = (row["scene"], row["object_id"])
            if key in common_objects and np.isfinite(error):
                common_errors.append(error)

            coverages.append(row["object_coverage_pct"])

        # Missing predictions remain unavailable rather than counting as zero error
        availability = 100 * len(estimates) / len(group) if group else np.nan

        summary.append({
            "method": method,
            "detected_objects": len(group),
            "objects_with_estimate": len(estimates),
            "availability_pct": availability,
            "objects_evaluated": len(errors),
            "object_mae_cm": np.mean(errors) if errors else np.nan,
            "median_object_error_cm": np.median(errors) if errors else np.nan,
            "mean_object_coverage_pct": np.mean(coverages) if coverages else np.nan,
            "paired_objects_evaluated": len(paired_errors),
            "paired_object_mae_cm": np.mean(paired_errors) if paired_errors else np.nan,
            "common_objects_evaluated": len(common_errors),
            "common_object_mae_cm": np.mean(common_errors) if common_errors else np.nan
        })

    return summary
