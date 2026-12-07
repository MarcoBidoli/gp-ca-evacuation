
"""Visualization helpers and CLI for cellular-automaton room maps."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.widgets import Slider
from numpy.typing import ArrayLike

from gp_ca_evacuation.ca_simulation.pedestrian import Pedestrian
from gp_ca_evacuation.cell_types import CellType

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILE = PROJECT_ROOT / "data" / "h3" / "h3_geometry.csv"
IMAGE_PATH = PROJECT_ROOT / "data" / "h3" / "h3_source.png"
OVERLAY_ALPHA = 0.45

CELL_COLORS = ["white", "black", "orange", "limegreen", "dodgerblue"]
CLASS_NAMES = {
    CellType.FREE.value: "Free",
    CellType.WALL.value: "Wall",
    CellType.OBSTACLE.value: "Obstacle",
    CellType.EXIT.value: "Exit",
    CellType.PEDESTRIAN.value: "Pedestrian",
}


def build_legend_handles(
    cell_ids: Sequence[int],
    include_pedestrian: bool = False,
) -> list[Patch | Line2D]:
    """Build legend handles for cell types and optionally pedestrians."""
    handles: list[Patch | Line2D] = [
        Patch(
            facecolor=CELL_COLORS[cell_id],
            edgecolor="gray",
            label=CLASS_NAMES[cell_id],
        )
        for cell_id in cell_ids
    ]

    if include_pedestrian:
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="None",
                color="blue",
                label=CLASS_NAMES[CellType.PEDESTRIAN.value],
            )
        )

    return handles


def visualize_room(
    geometry: ArrayLike,
    pedestrians: Sequence[Pedestrian],
) -> None:
    """Display a room grid with pedestrians as blue cell-centered dots."""
    display_grid = np.asarray(geometry).copy()
    display_grid[display_grid == CellType.PEDESTRIAN.value] = CellType.FREE.value

    valid_geometry_types = [
        CellType.FREE,
        CellType.WALL,
        CellType.OBSTACLE,
        CellType.EXIT,
    ]
    valid_geometry_values = [cell_type.value for cell_type in valid_geometry_types]

    if not np.isin(display_grid, valid_geometry_values).all():
        raise ValueError("Grid contains invalid geometry cell values.")

    rows, cols = display_grid.shape
    cmap = ListedColormap(CELL_COLORS[:4])
    norm = BoundaryNorm(np.arange(-0.5, 4.5, 1), cmap.N)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(display_grid, cmap=cmap, norm=norm, interpolation="nearest")

    for pedestrian in pedestrians:
        row, col = pedestrian.position
        ax.add_patch(
            Circle(
                (col, row),
                radius=0.4,
                facecolor="blue",
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
        )

    ax.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="deepskyblue", linewidth=0.35, alpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Empty room with pedestrians")

    legend_handles = build_legend_handles(
        valid_geometry_values,
        include_pedestrian=True,
    )
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1))

    fig.tight_layout(rect=(0, 0, 0.82, 1))
    plt.show()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize CA geometry")
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_FILE,
        help="Choose the geometry file to visualize",
    )
    parser.add_argument(
        "--grid-only",
        action="store_true",
        help="Display only the classified grid",
    )
    parser.add_argument(
        "--show-distances",
        action="store_true",
        help="Display distance values inside each grid cell",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_argument_parser().parse_args(argv)
    display_grid_only = args.grid_only or args.show_distances

    distance_path = (
        PROJECT_ROOT / "data" / "h3" / "h3_distances_map.csv"
        if args.file == DEFAULT_FILE
        else args.file.with_name(f"{args.file.stem}_distances_map.csv")
    )

    image = None
    if not display_grid_only:
        if not IMAGE_PATH.is_file():
            raise FileNotFoundError(f"Cannot load image: {IMAGE_PATH}")

        image = plt.imread(IMAGE_PATH)[..., :3]
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image, 0.0, 1.0) * 255
        image = image.astype(np.uint8)

        image_height, image_width = image.shape[:2]

    geometry = np.loadtxt(args.file, delimiter=",", dtype=np.uint8)
    rows, cols = geometry.shape

    print("Grid dimensions:", rows, "x", cols)

    if image is not None:
        print("Image dimensions:", image_width, "x", image_height)

    distances = None
    if args.show_distances:
        distances = np.loadtxt(distance_path, delimiter=",", dtype=np.float64)

        if distances.shape != geometry.shape:
            raise ValueError(
                f"Distance map dimensions {distances.shape} do not match "
                f"grid dimensions {geometry.shape}."
            )

    if not np.isin(geometry, list(CLASS_NAMES)).all():
        raise ValueError("Grid contains invalid class values.")

    if image is not None:
        cell_width_px = image_width / cols
        cell_height_px = image_height / rows

        print(f"Cell width: {cell_width_px:.2f} pixels")
        print(f"Cell height: {cell_height_px:.2f} pixels")

    cmap = ListedColormap(CELL_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, len(CELL_COLORS) + 0.5), cmap.N)

    fig, ax = plt.subplots(figsize=(16, 10))

    if display_grid_only:
        ax.imshow(geometry, cmap=cmap, norm=norm, interpolation="nearest")
    else:
        assert image is not None

        ax.imshow(
            geometry,
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            extent=(0, image_width, image_height, 0),
        )

        overlay_image = ax.imshow(image, alpha=OVERLAY_ALPHA)

        def update_overlay_alpha(alpha: float) -> None:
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

    if distances is not None:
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
                    color="white" if geometry[row, col] == CellType.WALL else "black",
                    fontsize=5,
                    clip_on=True,
                )

    if display_grid_only:
        ax.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    else:
        ax.set_xticks(np.arange(cols + 1) * cell_width_px, minor=True)
        ax.set_yticks(np.arange(rows + 1) * cell_height_px, minor=True)

    ax.grid(which="minor", color="deepskyblue", linewidth=0.35, alpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("H3 - CA Geometry Grid")

    legend_handles = build_legend_handles(list(CLASS_NAMES))
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=10,
    )

    if display_grid_only:
        fig.tight_layout(rect=(0, 0, 0.82, 1))
    else:
        fig.subplots_adjust(right=0.82)

    plt.show()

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


if __name__ == "__main__":
    main()
