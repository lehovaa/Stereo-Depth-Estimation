import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import PowerNorm


def save_figure(fig, path):
    # Save figures without opening a window
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def ground_truth(left, right, disparity, depth, path):
    # Show input images and the two ground-truth maps
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [(left[:, :, ::-1], "Left image", None, None),
              (right[:, :, ::-1], "Right image", None, None),
              (disparity, "GT disparity", "jet", "Pixels"),
              (depth, "GT depth", "viridis", "Meters")]

    for ax, (image, title, cmap, unit) in zip(axes, panels):
        im = ax.imshow(np.ma.masked_invalid(image), cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
        if unit:
            fig.colorbar(im, ax=ax, label=unit)

    save_figure(fig, path)


def harris_figure(response, image, path):
    # Show the original grayscale image next to the positive Harris response
    if image is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Original image")
        axes[0].axis("off")
        ax = axes[1]
    else:
        fig, ax = plt.subplots(figsize=(8, 5))

    # Display positive corner responses and make weaker responses visible
    # The original Harris values and detection threshold remain unchanged
    positive = np.ma.masked_invalid(np.maximum(response, 0))
    maximum = float(positive.max()) if positive.count() else 0
    norm = PowerNorm(gamma=0.4, vmin=0, vmax=maximum if maximum > 0 else 1)
    im = ax.imshow(positive, cmap="hot", norm=norm, interpolation="nearest")
    ax.set_title("Positive Harris response")
    fig.colorbar(im, ax=ax, label="Harris response (power-scaled display)")
    ax.axis("off")
    save_figure(fig, path)


def harris_and_cloud(response, points_3d, folder, image=None):
    # Display the Harris response and the reconstructed points in meters
    harris_figure(response, image, folder / "harris_response.png")

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    points = points_3d / 1000
    if len(points):
        im = ax.scatter(*points.T, c=points[:, 2], cmap="viridis", s=8)
        fig.colorbar(im, ax=ax, label="Depth (m)")
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    save_figure(fig, folder / "point_cloud.png")


def plot_map(ax, image, method, title, cmap, lo, hi, background=None):
    # Sparse triangulation predicts only at matched feature locations
    if method == "Triangulation":
        y, x = np.where(np.isfinite(image))

        # Show the matched locations on a faint grayscale image
        if background is not None:
            ax.imshow(background, cmap="gray", alpha=0.35,
                      interpolation="nearest")

        # Enlarge the displayed points without changing the original map
        im = ax.scatter(x, y, c=image[y, x], cmap=cmap, vmin=lo, vmax=hi,
                        s=12, edgecolors="0.25", linewidths=0.3)

        # Preserve image coordinates and dimensions
        height, width = image.shape
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_title(f"{title}\n{len(x)} points (enlarged)")

        if len(x) == 0:
            ax.text(0.5, 0.5, "No valid predictions", ha="center",
                    va="center", transform=ax.transAxes)
    else:
        # Dense methods retain their original pixel-by-pixel visualization
        im = ax.imshow(np.ma.masked_invalid(image), cmap=cmap,
                       vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title)

    ax.axis("off")
    return im


def stereo_comparison(predictions, path, max_disp, gt=None, background=None):
    # Use a single figure for all disparity and depth maps
    panels = dict(predictions)
    if gt is not None:
        panels = {"Ground truth": gt, **panels}
        values = gt[1][np.isfinite(gt[1])]
    else:
        values = np.concatenate([z[np.isfinite(z)] for _, z in panels.values()])

    # Share color scales so each method can be compared directly
    depth_min = float(values.min()) if len(values) else 0
    depth_max = float(values.max()) if len(values) else 1
    if gt is None and len(values):
        # Limit the visual scale to the 98th percentile without modifying predictions
        depth_max = float(np.percentile(values, 98))

    fig, axes = plt.subplots(2, len(panels), figsize=(4 * len(panels), 8),
                             squeeze=False)
    for i, (method, (disparity, depth)) in enumerate(panels.items()):
        for j, (image, cmap, lo, hi, unit) in enumerate([
            (disparity, "jet", 0, max_disp, "Pixels"),
            (depth, "viridis", depth_min, depth_max, "Meters")
        ]):
            ax = axes[j, i]
            title = method + (" disparity" if j == 0 else " depth")
            im = plot_map(ax, image, method, title, cmap, lo, hi, background)
            fig.colorbar(im, ax=ax, label=unit)

    save_figure(fig, path)


def triangulation_comparison(image, gt_depth, depth, path):
    # Compare the input image, reference depth and sparse predicted depth
    gt_values = gt_depth[np.isfinite(gt_depth)]
    lo = float(gt_values.min()) if len(gt_values) else 0
    hi = float(gt_values.max()) if len(gt_values) else 1

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original image")
    axes[0].axis("off")

    im = plot_map(axes[1], gt_depth, "Ground truth", "Ground-truth depth",
                  "viridis", lo, hi)
    fig.colorbar(im, ax=axes[1], label="Meters")

    im = plot_map(axes[2], depth, "Triangulation", "Predicted sparse depth",
                  "viridis", lo, hi, background=image)
    fig.colorbar(im, ax=axes[2], label="Meters")
    save_figure(fig, path)


def object_comparison(image, objects, rows, path):
    # Show the same detected objects with the depth estimated by every method
    methods = list(dict.fromkeys(row["method"] for row in rows))
    if not methods:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, method in zip(axes.flat, methods):
        ax.imshow(image[:, :, ::-1])
        ax.set_title(method)
        ax.axis("off")
        for obj in objects:
            row = next(r for r in rows if r["method"] == method
                       and r["object_id"] == obj["id"])
            x1, y1, x2, y2 = obj["box"]
            estimate = row["predicted_depth_m"]
            label = f'{obj["label"]}: {estimate:.2f} m' if np.isfinite(estimate) else f'{obj["label"]}: N/A'
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                                   fill=False, color="lime", linewidth=1.5))
            ax.text(x1, y1, label, color="white", fontsize=8,
                    bbox={"facecolor": "black", "alpha": 0.75, "pad": 2})
    save_figure(fig, path)


def rectified_preview(left, right, path):
    # Horizontal lines make it easier to inspect stereo alignment
    fig, axes = plt.subplots(1, 2, figsize=(10, 7))
    for ax, image, title in zip(axes, [left, right], ["Left", "Right"]):
        ax.imshow(image[:, :, ::-1])
        for y in range(50, image.shape[0], 100):
            ax.axhline(y, color="lime", linewidth=0.8)
        ax.set_title(title)
        ax.axis("off")
    save_figure(fig, path)



def depth_errors(predictions, masks, gt_depth, path, background=None):
    # Plot absolute depth errors in centimeters using the same scale
    errors = {}
    for method, (_, depth) in predictions.items():
        error = np.full(gt_depth.shape, np.nan)
        valid = masks[method]
        error[valid] = 100 * np.abs(depth[valid] - gt_depth[valid])
        errors[method] = error

    values = np.concatenate([e[np.isfinite(e)] for e in errors.values()])
    maximum = max(1, float(np.percentile(values, 95))) if len(values) else 1
    fig, axes = plt.subplots(1, len(errors), figsize=(4 * len(errors), 4), squeeze=False)
    for ax, (method, error) in zip(axes.flat, errors.items()):
        im = plot_map(ax, error, method, method, "magma", 0, maximum, background)
        fig.colorbar(im, ax=ax, label="Absolute error (cm)")
    save_figure(fig, path)
