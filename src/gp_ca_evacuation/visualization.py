
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_FILE = PROJECT_ROOT / "data" / "h3_geometry.csv"

parser = argparse.ArgumentParser(
    description="Visualize CA geometry"
)

parser.add_argument(
    "--file",
    type=Path,
    default=DEFAULT_FILE,
    help="Choose the geometry file to visualize"
)

parser.add_argument(
    "--grid-only",
    action="store_true",
    help="Display only the classified grid"
)

parser.add_argument(
    "--show-distances",
    action="store_true",
    help="Display distance values inside each grid cell"
)

args = parser.parse_args()

IMAGE_PATH = PROJECT_ROOT / "data" / "h3_source.png"
GRID_PATH = args.file
display_grid_only = args.grid_only or args.show_distances
DISTANCE_PATH = (
    PROJECT_ROOT / "data" / "h3_distances_map.csv"
    if args.file == DEFAULT_FILE
    else args.file.with_name(f"{args.file.stem}_distances_map.csv")
)
OVERLAY_ALPHA = 0.45
SHOW_GRID_LINES = True

FREE = 0
WALL = 1
OBSTACLE = 2
EXIT = 3

COLORS = [
    "white",       # FREE
    "black",       # WALL
    "orange",      # OBSTACLE
    "limegreen"    # EXIT
]

CLASS_NAMES = {
    FREE: "Free",
    WALL: "Wall",
    OBSTACLE: "Obstacle",
    EXIT: "Exit"
}

cmap = ListedColormap(COLORS)

norm = BoundaryNorm(
    [-0.5, 0.5, 1.5, 2.5, 3.5],
    cmap.N
)

if not display_grid_only:
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Cannot load image: {IMAGE_PATH}")

    image = plt.imread(IMAGE_PATH)[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0.0, 1.0) * 255
    image = image.astype(np.uint8)
    image_height, image_width = image.shape[:2]

# LOAD GRID
geometry = np.loadtxt(GRID_PATH, delimiter=",", dtype=np.uint8)
rows, cols = geometry.shape
print("Grid dimensions:", rows, "x", cols)
if not display_grid_only:
    print("Image dimensions:", image_width, "x", image_height)

if args.show_distances:
    distances = np.loadtxt(DISTANCE_PATH, delimiter=",", dtype=np.float64)
    if distances.shape != geometry.shape:
        raise ValueError(
            f"Distance map dimensions {distances.shape} do not match "
            f"grid dimensions {geometry.shape}."
        )

# Check class values
if not np.isin(geometry, [0, 1, 2, 3]).all():
    raise ValueError("Grid contains invalid class values.")

if not display_grid_only:
    cell_width_px = image_width / cols
    cell_height_px = image_height / rows
    print(f"Cell width: {cell_width_px:.2f} pixels")
    print(f"Cell height: {cell_height_px:.2f} pixels")

# VISUALIZATION
fig, ax = plt.subplots(figsize=(16, 10))
if display_grid_only: # Display only the classified grid
    ax.imshow(
        geometry,
        cmap=cmap,
        norm=norm,
        interpolation="nearest"
    )

else: # Default visualization
    #gGrid overlay
    ax.imshow(
        geometry,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        extent=(
            0,
            image_width,
            image_height,
            0
        )
    )

    # original image
    overlay_image = ax.imshow(image, alpha=OVERLAY_ALPHA)

    def update_overlay_alpha(alpha):
        overlay_image.set_alpha(alpha)
        fig.canvas.draw_idle()

    fig.subplots_adjust(bottom=0.2)
    alpha_slider_ax = fig.add_axes((0.2, 0.08, 0.6, 0.03))
    alpha_slider_ax.set_in_layout(False)
    alpha_slider = Slider(
        alpha_slider_ax,
        "Overlay alpha",
        valmin=0.0,
        valmax=1.0,
        valinit=OVERLAY_ALPHA,
        valstep=0.01,
    )
    alpha_slider.on_changed(update_overlay_alpha)

if args.show_distances:
    if display_grid_only:
        x_centers = np.arange(cols)
        y_centers = np.arange(rows)
    else:
        x_centers = (np.arange(cols) + 0.5) * cell_width_px
        y_centers = (np.arange(rows) + 0.5) * cell_height_px

    for row in range(rows):
        for col in range(cols):
            ax.text(
                x_centers[col],
                y_centers[row],
                f"{distances[row, col]:g}",
                ha="center",
                va="center",
                color="white" if geometry[row, col] == WALL else "black",
                fontsize=5,
                clip_on=True
            )

if SHOW_GRID_LINES:
    ax.set_xticks(
        np.arange(cols + 1) - 0.5 if display_grid_only
        else np.arange(cols + 1) * cell_width_px,
        minor=True
    )

    ax.set_yticks(
        np.arange(rows + 1) - 0.5 if display_grid_only
        else np.arange(rows + 1) * cell_height_px,
        minor=True
    )

    ax.grid(
        which="minor",
        color="deepskyblue",
        linewidth=0.35,
        alpha=0.8
    )

ax.set_xticks([])
ax.set_yticks([])

ax.set_title("H3 - CA Geometry Grid")

# Legend
legend_handles = []
for class_id, class_name in CLASS_NAMES.items():
    patch = Rectangle(
        (0, 0),
        1,
        1,
        facecolor=COLORS[class_id],
        edgecolor="gray",
        label=f"{class_id}: {class_name}"
    )

    legend_handles.append(patch)

ax.legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    fontsize=10
)

if display_grid_only:
    fig.tight_layout(rect=(0, 0, 0.82, 1))
else:
    fig.subplots_adjust(right=0.82)
plt.show()

# CLASS STATISTICS
print("\nGrid class statistics:")
total_cells = geometry.size
for class_id, class_name in CLASS_NAMES.items():
    count = np.count_nonzero(geometry == class_id)
    percentage = 100 * count / total_cells
    print(
        f"{class_name:10s}: "
        f"{count:5d} cells "
        f"({percentage:.2f}%)"
    )
