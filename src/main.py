# Run from the project root using python src/main.py --step benchmark
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from step1_dataset import load_calibration, read_pfm, disparity_to_depth
from step2_triangulation import avengers_assemble, harris_response
from step3_stereo_matching import sad_stereo_matching, sgbm_stereo_matching
from step5_evaluation import METHODS, evaluate_scene, summarize
from step6_object_detection import detect_objects, estimate_object_depth, evaluate_object
from step6_object_detection import summarize as summarize_objects
from step7_camera_calibration import (
    CHECKERBOARD, make_object_points, collect_calibration_points,
    calibrate_camera, reprojection_errors
)
from step8_pair_calibration import resize_intrinsics, read_image, calibrate_pair
from step9_real_world import (
    disparity_range, sparse_triangulation, masked_sad,
    filter_disparity, depth_from_disparity
)
import visualization as vis

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/middlebury/MiddEval3/trainingQ"
CALIBRATION = ROOT / "data/calibration"
SCENES = ["Adirondack", "Piano", "Pipes", "Playroom", "Shelves"]


def write_csv(path, rows):
    # Use the dictionary keys as the column names
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        if fields:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def update_csv(path, rows, keys):
    # Replace results for repeated experiments without duplicating rows
    if not rows:
        return
    old = []
    if path.exists():
        with path.open(newline="") as file:
            old = list(csv.DictReader(file))
    current = {tuple(str(row[key]) for key in keys) for row in rows}
    old = [row for row in old if tuple(row[key] for key in keys) not in current]
    write_csv(path, old + rows)


def read_color(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def load_scene(scene):
    # Load images, camera parameters and GT disparity from Middlebury
    folder = DATA / scene
    left = read_color(folder / "im0.png")
    right = read_color(folder / "im1.png")
    calibration = load_calibration(folder / "calib.txt")
    return left, right, calibration


def load_gt(scene, calibration):
    disparity = read_pfm(DATA / scene / "disp0GT.pfm")
    return disparity, disparity_to_depth(disparity, calibration)


def save_prediction(folder, scene, method, disparity, depth):
    # Keep the filenames expected by the Step 5 evaluation functions
    folder.mkdir(parents=True, exist_ok=True)
    name = METHODS[method]
    np.save(folder / f"{scene}_{name}_disparity.npy", disparity)
    np.save(folder / f"{scene}_{name}_depth.npy", depth)


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def load_raft(device):
    # Import the pretrained model only when a RAFT experiment is requested
    from step4_deep_stereo import load_model
    return load_model(device)


def raft_prediction(model, left_path, right_path, device):
    from step4_deep_stereo import prepare_image, predict_disparity
    left = prepare_image(left_path, device)
    right = prepare_image(right_path, device)
    return predict_disparity(model, left, right, device)


def load_yolo():
    from ultralytics import YOLO
    return YOLO(str(ROOT / "third_party/yolo/yolo11n-seg.pt"))


def benchmark(steps, scenes, output, device):
    # Load each pretrained model once instead of once per scene
    raft = load_raft(device) if 4 in steps else None
    yolo = load_yolo() if 6 in steps else None
    runtime_rows = []
    pixel_rows = []
    object_rows = []

    for scene in scenes:
        print("Middlebury:", scene, flush=True)
        folder = output / "middlebury" / scene
        predictions_dir = folder / "predictions"
        figures = folder / "figures"
        left, right, calibration = load_scene(scene)
        gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        max_disp = int(calibration["ndisp"])
        gt_disparity, gt_depth = load_gt(scene, calibration)

        # Step 1: Visualize the dataset and ground truth
        if 1 in steps:
            vis.ground_truth(left, right, gt_disparity, gt_depth,
                             figures / "ground_truth.png")

        # Step 2: Sparse feature matching and triangulation
        if 2 in steps:
            (d, z, points), runtime = timed(
                avengers_assemble, gray_left, gray_right, calibration
            )
            save_prediction(predictions_dir, scene, "Triangulation", d, z)
            np.save(predictions_dir / "points_3d.npy", points)
            vis.harris_and_cloud(harris_response(gray_left), points, figures)
            runtime_rows.append({"scene": scene, "method": "Triangulation",
                                 "runtime_s": runtime, "device": "cpu"})

        # Step 3: Traditional dense stereo matching
        if 3 in steps:
            for method, function in [("SAD", sad_stereo_matching),
                                     ("SGBM", sgbm_stereo_matching)]:
                d, runtime = timed(function, gray_left, gray_right, max_disp)
                z = disparity_to_depth(d, calibration)
                save_prediction(predictions_dir, scene, method, d, z)
                runtime_rows.append({"scene": scene, "method": method,
                                     "runtime_s": runtime, "device": "cpu"})

        # Step 4: Deep stereo matching using pretrained RAFT-Stereo
        if 4 in steps:
            source = DATA / scene
            d, runtime = raft_prediction(raft, source / "im0.png",
                                          source / "im1.png", device)
            d[(~np.isfinite(d)) | (d < 0) | (d >= max_disp)] = np.nan
            save_prediction(predictions_dir, scene, "RAFT-Stereo", d,
                            disparity_to_depth(d, calibration))
            runtime_rows.append({"scene": scene, "method": "RAFT-Stereo",
                                 "runtime_s": runtime, "device": device})

        # Step 5: Evaluate saved predictions against GT
        if 5 in steps:
            rows, predictions, masks, _ = evaluate_scene(
                scene, DATA, predictions_dir
            )
            pixel_rows.extend(rows)

            vis.stereo_comparison(
                predictions, figures / "stereo_comparison.png",
                max_disp, gt=(gt_disparity, gt_depth),
                background=gray_left
            )

            vis.depth_errors(
                predictions, masks, gt_depth,
                figures / "depth_errors.png",
                background=gray_left
            )

            vis.triangulation_comparison(
                gray_left, gt_depth,
                predictions["Triangulation"][1],
                figures / "triangulation.png"
            )

            vis.harris_figure(
                harris_response(gray_left), gray_left,
                figures / "harris_response.png"
            )

        # Step 6: Compare median predicted and reference object depths
        if 6 in steps:
            depths = {method: np.load(predictions_dir / f"{scene}_{name}_depth.npy")
                      for method, name in METHODS.items()}
            objects = detect_objects(yolo, left)
            rows = []
            for obj in objects:
                rows.extend(evaluate_object(scene, obj, gt_depth, depths))
            object_rows.extend(rows)
            vis.object_comparison(left, objects, rows, figures / "object_comparison.png")

    # Save measured runtimes and evaluation tables
    evaluation = output / "evaluation"
    update_csv(evaluation / "runtime.csv", runtime_rows, ["scene", "method"])
    if 5 in steps:
        write_csv(evaluation / "per_scene_metrics.csv", pixel_rows)
        write_csv(evaluation / "mean_metrics.csv", summarize(pixel_rows))
    if 6 in steps:
        write_csv(evaluation / "per_object_metrics.csv", object_rows)
        write_csv(evaluation / "object_summary.csv", summarize_objects(object_rows))


def camera_calibration(output, square_mm, orientation, exclude):
    # Step 7: Estimate the phone intrinsics from checkerboard photographs
    folder = output / "calibration" / orientation
    folder.mkdir(parents=True, exist_ok=True)
    obj, img, size, files, records = collect_calibration_points(
        CALIBRATION / "images", square_mm, orientation, exclude
    )
    rms, K, dist, rvecs, tvecs = calibrate_camera(obj, img, size)
    errors = reprojection_errors(obj, img, K, dist, rvecs, tvecs)
    path = folder / "intrinsics.npz"
    np.savez(path, K=K, dist=dist, image_size=size, square_size_mm=square_mm,
             checkerboard=CHECKERBOARD, rms=rms, rvecs=rvecs, tvecs=tvecs,
             per_view_rms=errors, filenames=[p.name for p in files])

    # Record which photos were used and their individual reprojection errors
    per_view = dict(zip([p.name for p in files], errors))
    write_csv(folder / "calibration_errors.csv", [
        {"filename": name, "status": status, "rms_px": per_view.get(name, "")}
        for name, status, _ in records
    ])
    example = read_color(files[0])
    overlay = example.copy()
    cv2.drawChessboardCorners(overlay, CHECKERBOARD, img[0], True)
    cv2.imwrite(str(folder / "checkerboard_corners.jpg"), overlay)
    cv2.imwrite(str(folder / "undistorted_example.jpg"),
                cv2.undistort(example, K, dist))
    print("Images used:", len(files), "RMS:", rms, "px")
    if len(files) < 15:
        print("WARNING: preliminary calibration with fewer than 15 views")
    return path


def pair_calibration(output, intrinsics):
    # Step 8: Calculate the geometry of each pair separately
    folder = output / "calibration" / "pairwise"
    folder.mkdir(parents=True, exist_ok=True)

    with np.load(intrinsics, allow_pickle=False) as params:
        original_size = tuple(params["image_size"])
        K, size = resize_intrinsics(params["K"], original_size)
        dist = params["dist"]
        square_mm = float(params["square_size_mm"])
        pattern = tuple(int(n) for n in params["checkerboard"])

    object_points = make_object_points(square_mm, pattern)
    records = []
    for i in range(1, 10):
        key = f"{i:02d}"
        try:
            # The existing photos are already named 01_left, 01_right and so on
            paths = []
            for side in ("left", "right"):
                matches = [p for p in (CALIBRATION / "stereo" / side).glob(f"{key}_{side}.*")
                           if p.suffix.lower() in (".jpg", ".jpeg")]
                if len(matches) != 1:
                    raise ValueError(f"Expected one JPEG for {key}_{side}")
                paths.append(matches[0])
            left, right = [read_image(p, original_size, size) for p in paths]
            record, params, lrect, rrect, lv, rv = calibrate_pair(
                left, right, K, dist, object_points, pattern, size, square_mm, key
            )
            pair = folder / f"pair_{key}"
            pair.mkdir(exist_ok=True)
            np.savez(pair / "pair_params.npz", **params)
            cv2.imwrite(str(pair / "left_rectified.png"), lrect)
            cv2.imwrite(str(pair / "right_rectified.png"), rrect)
            np.save(pair / "left_valid.npy", lv)
            np.save(pair / "right_valid.npy", rv)
            vis.rectified_preview(lrect, rrect, pair / "rectified_preview.jpg")
        except (ValueError, cv2.error, AttributeError) as error:
            record = {"pair": key, "status": "failed", "reason": str(error)}
        records.append(record)
        print("Pair", key, record["status"], record.get("reason", ""))

    # Only pairs listed as candidates in this run will be used in Step 9
    write_csv(folder / "pair_summary.csv", records)
    print("Candidates:", sum(row["status"] == "candidate" for row in records))
    print("Pairwise calibrations are provisional, not independently validated")
def candidate_ids(folder):
    # Use only calibration pairs that passed the latest diagnostic checks
    with (Path(folder) / "pair_summary.csv").open(newline="") as file:
        return [
            row["pair"].zfill(2) for row in csv.DictReader(file)
            if row["status"] == "candidate"
        ]


def load_pair(folder):
    # Load rectified images, valid pixel masks and metric camera geometry
    folder = Path(folder)
    left = cv2.imread(str(folder / "left_rectified.png"))
    right = cv2.imread(str(folder / "right_rectified.png"))

    if left is None or right is None or left.shape != right.shape:
        raise ValueError("Missing or inconsistent stereo images")

    lv = np.load(folder / "left_valid.npy", allow_pickle=False).astype(bool)
    rv = np.load(folder / "right_valid.npy", allow_pickle=False).astype(bool)

    with np.load(folder / "pair_params.npz", allow_pickle=False) as data:
        parameters = {key: data[key] for key in data.files}

    if not bool(parameters["accepted"]) or str(parameters["status"]) != "candidate":
        raise ValueError("The pair did not pass calibration checks")

    height, width = left.shape[:2]

    if (lv.shape != (height, width) or rv.shape != lv.shape
            or tuple(parameters["image_size"]) != (width, height)):
        raise ValueError("Image, mask and calibration sizes disagree")

    P1 = parameters["P1"]
    P2 = parameters["P2"]

    # Derive focal length in pixels and baseline in millimeters from P1 and P2
    f = float(P1[0, 0])
    baseline = float(-P2[0, 3] / P2[0, 0])
    doffs = float(P2[0, 2] - P1[0, 2])

    # Rectification should give horizontal stereo with zero disparity offset
    valid_geometry = (
        np.isfinite(f) and f > 0
        and np.isfinite(baseline) and baseline > 0
        and np.isclose(baseline, float(parameters["baseline_mm"]), rtol=1e-4)
        and np.isclose(P1[0, 0], P2[0, 0])
        and abs(doffs) < 1e-4
        and abs(P2[1, 3]) < 1e-5
        and np.allclose(P1[:, 3], 0)
    )

    if not valid_geometry:
        raise ValueError("Unexpected rectified projection geometry")

    return left, right, lv, rv, parameters, f, baseline


def real_world(output, device):
    # Step 9: Run all four methods on the accepted rectified stereo pairs
    calibration_dir = output / "calibration" / "pairwise"
    ids = candidate_ids(calibration_dir)
    if not ids:
        print("No candidate stereo pairs available")
        return

    raft = load_raft(device)
    yolo = load_yolo()
    pixel_rows = []
    object_rows = []
    for key in ids:
        print("Real-world pair:", key, flush=True)
        source = calibration_dir / f"pair_{key}"
        folder = output / "real_world" / f"pair_{key}"
        folder.mkdir(parents=True, exist_ok=True)
        left, right, lv, rv, params, f, baseline = load_pair(source)
        gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        max_disp = disparity_range(f, baseline, left.shape[1])

        # Sparse triangulation directly produces metric depth
        (d, z), runtime = timed(
            sparse_triangulation, gray_left, gray_right, lv, rv,
            params["P1"], params["P2"], max_disp
        )
        d = filter_disparity(d, lv, rv, max_disp)
        z[~np.isfinite(d)] = np.nan
        predictions = {"Triangulation": (d, z)}
        runtimes = {"Triangulation": runtime}

        # Calculate dense disparity using the three remaining methods
        sad, runtimes["SAD"] = timed(masked_sad, gray_left, gray_right, lv, rv, max_disp)
        sgbm, runtimes["SGBM"] = timed(sgbm_stereo_matching, gray_left, gray_right, max_disp)
        deep, runtimes["RAFT-Stereo"] = raft_prediction(
            raft, source / "left_rectified.png", source / "right_rectified.png", device
        )
        for method, d, patch in [("SAD", sad, 9), ("SGBM", sgbm, 5), ("RAFT-Stereo", deep, 1)]:
            d = filter_disparity(d, lv, rv, max_disp, patch)
            predictions[method] = (d, depth_from_disparity(d, f, baseline))

        # Store all maps in a single file for this pair
        arrays = {}
        for method, (d, z) in predictions.items():
            arrays[METHODS[method] + "_disparity"] = d
            arrays[METHODS[method] + "_depth"] = z
            count = int(np.count_nonzero(np.isfinite(z) & lv))
            pixel_rows.append({
                "pair": key, "method": method, "runtime_s": runtimes[method],
                "valid_pixels": count, "coverage_pct": 100 * count / lv.sum() if lv.any() else np.nan
            })
        np.savez_compressed(folder / "predictions.npz", **arrays)
        vis.stereo_comparison(predictions, folder / "stereo_comparison.png", max_disp)

        # Share the same object masks across all methods
        objects = detect_objects(yolo, left)
        rows = []
        usable_objects = []
        for obj in objects:
            obj["mask"] = obj["mask"] & lv
            if not obj["mask"].any():
                continue
            usable_objects.append(obj)
            for method, (_, depth) in predictions.items():
                estimate, count, coverage = estimate_object_depth(depth, obj["mask"])
                rows.append({
                    "pair": key, "object_id": obj["id"], "label": obj["label"],
                    "confidence": obj["confidence"], "method": method,
                    "valid_prediction_pixels": count, "object_coverage_pct": coverage,
                    "predicted_depth_m": estimate
                })

        object_rows.extend(rows)
        vis.object_comparison(left, usable_objects, rows, folder / "object_comparison.png")
        if usable_objects:
            np.savez_compressed(folder / "object_masks.npz",
                                ids=[obj["id"] for obj in usable_objects],
                                masks=np.stack([obj["mask"] for obj in usable_objects]))

    write_csv(output / "real_world" / "pixel_summary.csv", pixel_rows)
    write_csv(output / "real_world" / "object_distances.csv", object_rows)
    print("Real-world distances are provisional because no physical GT was supplied")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", default="benchmark",
                        choices=[str(i) for i in range(1, 10)] +
                                ["benchmark", "calibration", "real-world", "all"])
    parser.add_argument("--scene", choices=SCENES,
                        help="Run one Middlebury scene for testing; use a separate output folder")
    parser.add_argument("--output", type=Path, default=ROOT / "results_clean")
    parser.add_argument("--device", choices=["cpu", "mps"])
    parser.add_argument("--square-mm", type=float, default=23)
    parser.add_argument("--orientation", choices=["portrait", "landscape"], default="portrait")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--intrinsics", type=Path)
    args = parser.parse_args()

    groups = {"benchmark": range(1, 7), "calibration": [7, 8],
              "real-world": [8, 9], "all": range(1, 10)}
    steps = set(groups[args.step]) if args.step in groups else {int(args.step)}
    device = args.device or "cpu"
    if 4 in steps or 9 in steps:
        import torch
        device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    if steps.intersection(range(1, 7)):
        benchmark(steps, [args.scene] if args.scene else SCENES, args.output, device)

    # Use existing intrinsics when explicitly supplied instead of recalibrating
    intrinsics = args.intrinsics or args.output / "calibration" / args.orientation / "intrinsics.npz"
    if 7 in steps and args.intrinsics is None:
        intrinsics = camera_calibration(args.output, args.square_mm,
                                         args.orientation, args.exclude)
    if 8 in steps:
        pair_calibration(args.output, intrinsics)
    if 9 in steps:
        real_world(args.output, device)

    print("Results saved to:", args.output)


if __name__ == "__main__":
    main()
