# Evaluation ideas come from benchmark: https://vision.middlebury.edu/stereo/eval3/
import numpy as np
from pathlib import Path

from step1_dataset import load_calibration, read_pfm, disparity_to_depth

# Convinient for comparison
METHODS = {
    "Triangulation": "triangulation",
    "SAD": "SAD",
    "SGBM": "SGBM",
    "RAFT-Stereo": "RAFT"
}

DENSE_METHODS = ["SAD", "SGBM", "RAFT-Stereo"]

METRICS = [
    "disparity_epe_px",
    "bad2_pct",
    "bad4_pct",
    "depth_mae_cm",
    "depth_rmse_cm",
    "depth_median_ae_cm",
    "depth_absrel_pct"
]

# Plan:
# 1. Load GT and saved predictions
# 2. Define valid pixels for each evaluation protocol
# 3. Calculate disparity errors, depth errors and coverage
# 4. Avg results across scenes


def calculate_metrics(disparity, depth, gt_disparity, gt_depth, mask):
    # Count the pixels selected for evaluation
    count = int(mask.sum())
    result = {"evaluated_pixels": count}

    # If there are no valid pixels, the errors cannot be calculated
    if count == 0:
        for metric in METRICS:
            result[metric] = np.nan
        return result

    # Absolute differences between predicted and ground-truth values
    disparity_error = np.abs(disparity[mask].astype(float) - gt_disparity[mask])
    depth_error = np.abs(depth[mask].astype(float) - gt_depth[mask])

    # EPE: mean absolute disparity error (pixels)
    result["disparity_epe_px"] = np.mean(disparity_error)

    # Bad-2 and Bad-4: percentage of disparity errors greater than 2 or 4 pixels
    result["bad2_pct"] = 100 * np.mean(disparity_error > 2)
    result["bad4_pct"] = 100 * np.mean(disparity_error > 4)

    # Depth MAE: mean absolute error, converted from meters to centimeters
    result["depth_mae_cm"] = 100 * np.mean(depth_error)

    # RMSE: square root of the mean squared error; penalizes large errors
    result["depth_rmse_cm"] = 100 * np.sqrt(np.mean(depth_error ** 2))

    # Median absolute error: less sensitive to extreme outliers than MAE
    result["depth_median_ae_cm"] = 100 * np.median(depth_error)

    # Absolute relative error: mean error divided by GT depth, as a percentage
    result["depth_absrel_pct"] = 100 * np.mean(depth_error / gt_depth[mask])

    return result


def evaluate_scene(scene, data_dir, results_dir):
    # Load the calibration and ground-truth maps for the scene
    folder = Path(data_dir) / scene
    results_dir = Path(results_dir)

    calibration = load_calibration(str(folder / "calib.txt"))
    gt_disparity = read_pfm(str(folder / "disp0GT.pfm"))
    gt_depth = disparity_to_depth(gt_disparity, calibration)

    # Ground truth must be finite and have positive depth
    gt_valid = np.isfinite(gt_disparity) & np.isfinite(gt_depth) & (gt_depth > 0)
    gt_count = int(gt_valid.sum())

    if gt_count == 0:
        raise ValueError("No valid ground truth for " + scene)

    predictions = {}
    masks = {}

    # Load the saved disparity and depth maps for each stereo method
    for method, suffix in METHODS.items():
        disparity = np.load(results_dir / f"{scene}_{suffix}_disparity.npy")
        depth = np.load(results_dir / f"{scene}_{suffix}_depth.npy")

        if disparity.shape != gt_depth.shape or depth.shape != gt_depth.shape:
            raise ValueError("Prediction shape does not match GT: " + method)

        predictions[method] = (disparity, depth)

        # Evaluate predictions only where the prediction and GT are valid
        masks[method] = (
            gt_valid & np.isfinite(disparity) & np.isfinite(depth) & (depth > 0)
        )

    # All shared: pixels with valid predictions from every method
    all_shared = gt_valid.copy()
    for method in METHODS:
        all_shared = all_shared & masks[method]

    # Dense shared: common pixels for SAD, SGBM and RAFT only
    dense_shared = gt_valid.copy()
    for method in DENSE_METHODS:
        dense_shared = dense_shared & masks[method]

    # Compare the four methods using their own valid pixels and shared pixels
    protocols = [
        ("native", METHODS),
        ("all_shared", METHODS),
        ("dense_shared", DENSE_METHODS)
    ]

    rows = []

    for protocol, methods in protocols:
        for method in methods:
            if protocol == "native":
                mask = masks[method]
            elif protocol == "all_shared":
                mask = all_shared
            else:
                mask = dense_shared

            disparity, depth = predictions[method]

            # Coverage: percentage of GT-valid pixels with valid predictions.
            row = {
                "scene": scene,
                "protocol": protocol,
                "method": method,
                "gt_valid_pixels": gt_count,
                "native_coverage_pct": 100 * masks[method].sum() / gt_count,
                "evaluated_coverage_pct": 100 * mask.sum() / gt_count
            }

            # Add the calculated errors to the result for this method.
            row.update(calculate_metrics(disparity, depth, gt_disparity, gt_depth, mask))
            rows.append(row)

    # Return the maps and masks as well, so the execution script can plot errors
    return rows, predictions, masks, gt_depth


def summarize(rows):
    # Calculate mean results across scenes, giving each scene equal weight
    summary = []

    for protocol in ["native", "all_shared", "dense_shared"]:
        for method in METHODS:
            group = [
                row for row in rows
                if row["protocol"] == protocol and row["method"] == method
            ]

            if not group:
                continue

            item = {
                "protocol": protocol,
                "method": method,
                "scene_count": len(group),
                "scenes_with_predictions": sum(row["evaluated_pixels"] > 0 for row in group),
                "total_evaluated_pixels": sum(row["evaluated_pixels"] for row in group)
            }

            for metric in ["native_coverage_pct", "evaluated_coverage_pct"] + METRICS:
                # Exclude NaN values from scenes where the error could not be computed
                values = np.array([row[metric] for row in group], dtype=float)
                values = values[np.isfinite(values)]

                if len(values) > 0:
                    item[metric] = np.mean(values)
                else:
                    item[metric] = np.nan

            summary.append(item)

    return summary
