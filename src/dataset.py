from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/middlebury/MiddEval3/trainingQ"
RESULTS_DIR = ROOT / "results"


# 1. Load camera calibration parameters
def load_calibration(path):
    calibration = {}

    with open(path, "r") as file:
        for line in file:
            key, value = line.strip().split("=", 1)

            if key in ["cam0", "cam1"]:
                rows = value.strip("[]").split(";")
                calibration[key] = np.array([
                    [float(x) for x in row.split()]
                    for row in rows
                ])
            else:
                calibration[key] = float(value)

    return calibration


# 2. Convert disparity into metric depth
def disparity_to_depth(disparity, calibration):
    f = calibration["cam0"][0, 0]
    B = calibration["baseline"]
    doffs = calibration["doffs"]

    depth = np.full(disparity.shape, np.nan)
    valid = (
        np.isfinite(disparity)
        & (disparity + doffs > 0)
    )

    # Convert millimeters into meters
    depth[valid] = (
        f * B / (disparity[valid] + doffs)
    ) / 1000

    return depth

def read_pfm(path):
    with open(path, "rb") as file:
        header = file.readline().decode().strip()

        if header != "Pf":
            raise ValueError("Expected grayscale PFM")

        width, height = map(
            int, file.readline().decode().split()
        )

        scale = float(file.readline().decode().strip())
        endian = "<" if scale < 0 else ">"

        data = np.fromfile(file, dtype=endian + "f4")
        data = data.reshape(height, width)
        data = np.flipud(data)

    return data

# 3. Load an entire stereo scene
def load_scene(scene_name):
    folder = DATA_DIR / scene_name

    left = cv2.imread(str(folder / "im0.png"))
    right = cv2.imread(str(folder / "im1.png"))

    disparity = read_pfm(folder / "disp0GT.pfm")

    if left is None or right is None or disparity is None:
        raise FileNotFoundError(
            f"Missing or unreadable files in {folder}"
        )

    left = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    right = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)

    calibration = load_calibration(folder / "calib.txt")
    depth = disparity_to_depth(disparity, calibration)

    return left, right, disparity, depth, calibration


# 4. Visualize the scene
def visualize_scene(scene_name):
    left, right, disparity, depth, calib = load_scene(
        scene_name
    )

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(left)
    axes[0].set_title("Left image")

    axes[1].imshow(right)
    axes[1].set_title("Right image")

    im = axes[2].imshow(
        np.ma.masked_invalid(disparity), cmap="jet"
    )
    axes[2].set_title("GT disparity")
    fig.colorbar(im, ax=axes[2], label="Pixels")

    im = axes[3].imshow(depth, cmap="viridis")
    axes[3].set_title("GT depth")
    fig.colorbar(im, ax=axes[3], label="Meters")

    for ax in axes:
        ax.axis("off")

    plt.suptitle(scene_name)
    plt.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)

    plt.savefig(
        RESULTS_DIR / f"{scene_name}_ground_truth.png",
        dpi=200
    )

    valid_disp = disparity[np.isfinite(disparity)]

    print("Minimum disparity:", valid_disp.min(), "px")
    print("Maximum disparity:", valid_disp.max(), "px")
    print("Scene:", scene_name)
    print("Image shape:", left.shape)
    print("Disparity shape:", disparity.shape)
    print("Depth shape:", depth.shape)
    print("Focal length:", calib["cam0"][0, 0], "px")
    print("Baseline:", calib["baseline"], "mm")
    print("Minimum depth:", np.nanmin(depth), "m")
    print("Maximum depth:", np.nanmax(depth), "m")
    print("Valid pixels:", np.isfinite(depth).sum())

    plt.close(fig)


if __name__ == "__main__":
    scenes = [
        "Adirondack",
        "Piano",
        "Pipes",
        "Playroom",
        "Shelves"
    ]

    for scene in scenes:
        print("\n" + "=" * 40)
        visualize_scene(scene)
