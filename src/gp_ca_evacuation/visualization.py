"""Pygame visualization for cellular-automaton room maps."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pygame
from numpy.typing import ArrayLike, NDArray

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap
from gp_ca_evacuation.geometry_io import load_geometry_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILE = PROJECT_ROOT / "data" / "h3" / "h3_geometry.csv"

CELL_SIZE = 48
UI_SCALE = 1
SIMULATION_STEP_INTERVAL_MS = 250
EVACUATION_FINISHED_DISPLAY_MS = 2_000

# palette
BG_COLOR = (39, 39, 42)
FREE_COLOR = (245, 245, 244)
WALL_COLOR = (63, 63, 70)
OBSTACLE_COLOR = (224, 108, 70)
EXIT_COLOR = (22, 163, 74)
GRID_LINE_COLOR = (212, 206, 194)
WALL_TEXT_COLOR = (244, 244, 245)
LABEL_TEXT_COLOR = (28, 25, 23)

PEDESTRIAN_COLOR = (37, 99, 235)

CELL_COLORS = {
    CellType.FREE.value: FREE_COLOR,
    CellType.WALL.value: WALL_COLOR,
    CellType.OBSTACLE.value: OBSTACLE_COLOR,
    CellType.EXIT.value: EXIT_COLOR,
    CellType.PEDESTRIAN.value: FREE_COLOR,
}


class PygameVisualizer:
    """Render a grid and pedestrian positions"""

    def __init__(
        self,
        grid: ArrayLike,
        pedestrian_positions: ArrayLike | None = None,
        distances: ArrayLike | None = None,
        cell_size: int = CELL_SIZE,
        ui_scale: int = UI_SCALE,
    ) -> None:
        self.grid = np.asarray(grid).copy()

        if self.grid.ndim != 2 or not self.grid.size:
            raise ValueError("Grid must be a non-empty 2D array.")

        if not np.isin(self.grid, list(CELL_COLORS)).all():
            raise ValueError("Grid contains invalid cell values.")

        cell_size = int(cell_size)
        ui_scale = int(ui_scale)

        if cell_size <= 0 or ui_scale <= 0:
            raise ValueError("cell_size and ui_scale must be greater than zero.")

        self.cell_size = cell_size
        self.ui_scale = ui_scale
        self._px_cell = self.cell_size * self.ui_scale

        positions = [
            tuple(position)
            for position in np.argwhere(self.grid == CellType.PEDESTRIAN.value)
        ]

        self.grid[self.grid == CellType.PEDESTRIAN.value] = CellType.FREE.value

        if pedestrian_positions is not None:
            supplied_positions = np.asarray(pedestrian_positions)

            if supplied_positions.ndim == 1 and supplied_positions.size == 0:
                supplied_positions = supplied_positions.reshape((0, 2))

            if (
                supplied_positions.ndim != 2
                or supplied_positions.shape[1] != 2
                or not np.issubdtype(supplied_positions.dtype, np.integer)
            ):
                raise ValueError(
                    "Pedestrian positions must be an integer array of shape (n, 2)."
                )

            positions.extend(tuple(position) for position in supplied_positions)

        self.set_pedestrian_positions(positions)

        self.distances: NDArray[np.float64] | None = None
        if distances is not None:
            self.distances = np.asarray(distances, dtype=np.float64)
            if self.distances.shape != self.grid.shape:
                raise ValueError("Distance map dimensions must match the grid.")

        self._label_cache: dict[
            tuple[int, str, tuple[int, int, int]],
            pygame.Surface,
        ] = {}

    def set_pedestrian_positions(self, positions: ArrayLike) -> None:
        """Replace the rendered pedestrian positions with an integer (n, 2) array."""
        supplied_positions = np.asarray(positions)

        if supplied_positions.ndim == 1 and supplied_positions.size == 0:
            supplied_positions = np.empty((0, 2), dtype=np.int64)

        if (
            supplied_positions.ndim != 2
            or supplied_positions.shape[1] != 2
            or not np.issubdtype(supplied_positions.dtype, np.integer)
        ):
            raise ValueError(
                "Pedestrian positions must be an integer array of shape (n, 2)."
            )

        normalized_positions = np.asarray(
            sorted({(int(row), int(col)) for row, col in supplied_positions}),
            dtype=np.int64,
        ).reshape((-1, 2))

        if normalized_positions.size:
            rows, cols = self.grid.shape
            if (
                (normalized_positions[:, 0] < 0).any()
                or (normalized_positions[:, 0] >= rows).any()
                or (normalized_positions[:, 1] < 0).any()
                or (normalized_positions[:, 1] >= cols).any()
            ):
                raise ValueError("Pedestrian position is outside the grid.")

        self.pedestrian_positions = normalized_positions
        self.pedestrian_set = {
            (int(row), int(col)) for row, col in normalized_positions
        }

    @staticmethod
    def _pedestrian_border_color(
        background: tuple[int, int, int],
    ) -> tuple[int, int, int]:
        """Choose a contrasting border based on background luminance."""
        r, g, b = background
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return (15, 23, 42) if luminance > 140 else (255, 255, 255)

    def _get_label_surface(
        self,
        text: str,
        color: tuple[int, int, int],
        cell_px: int,
    ) -> pygame.Surface:
        font_px = max(11, int(round(cell_px * 0.34)))
        key = (font_px, text, color)

        cached = self._label_cache.get(key)
        if cached is not None:
            return cached

        if not pygame.font.get_init():
            pygame.font.init()

        font = pygame.font.SysFont(
            ["SF Pro Text", "Helvetica Neue", "Arial", "DejaVu Sans"],
            font_px,
            bold=False,
        )
        surf = font.render(text, True, color)
        self._label_cache[key] = surf
        return surf

    def draw(self, surface: pygame.Surface) -> None:
        """Draw a sharp square-cell grid centered in the window."""
        rows, cols = self.grid.shape
        win_w, win_h = surface.get_size()

        # Snap cell size to an exact integer so grid seams never blur or drift.
        cell_px = max(1, min(win_w // cols, win_h // rows))
        grid_w = cell_px * cols
        grid_h = cell_px * rows

        offset_x = (win_w - grid_w) // 2
        offset_y = (win_h - grid_h) // 2

        surface.fill(BG_COLOR)

        for row in range(rows):
            for col in range(cols):
                cell_type = int(self.grid[row, col])
                is_pedestrian = (row, col) in self.pedestrian_set

                rect = pygame.Rect(
                    offset_x + col * cell_px,
                    offset_y + row * cell_px,
                    cell_px,
                    cell_px,
                )

                if cell_type == CellType.WALL.value:
                    fill_color = WALL_COLOR
                elif cell_type == CellType.OBSTACLE.value:
                    fill_color = OBSTACLE_COLOR
                elif cell_type == CellType.EXIT.value:
                    fill_color = EXIT_COLOR
                else:
                    fill_color = FREE_COLOR

                pygame.draw.rect(surface, fill_color, rect)

                if cell_type == CellType.WALL.value and cell_px >= 18:
                    label = self._get_label_surface("500", WALL_TEXT_COLOR, cell_px)
                    if label.get_width() <= cell_px - 4:
                        surface.blit(label, label.get_rect(center=rect.center))
                elif (
                    not is_pedestrian
                    and self.distances is not None
                    and cell_type in (CellType.FREE.value, CellType.EXIT.value)
                    and cell_px >= 18
                ):
                    d = float(self.distances[row, col])
                    if np.isfinite(d) and d < 500 and d > 0:
                        label = self._get_label_surface(
                            f"{d:g}", LABEL_TEXT_COLOR, cell_px
                        )
                        if label.get_width() <= cell_px - 4:
                            surface.blit(label, label.get_rect(center=rect.center))

                # Crisp 1px border per cell
                pygame.draw.rect(surface, GRID_LINE_COLOR, rect, width=1)

        # Outer crisp border around the entire grid
        pygame.draw.rect(
            surface,
            GRID_LINE_COLOR,
            pygame.Rect(offset_x, offset_y, grid_w, grid_h),
            width=1,
        )

        # Draw blue circles for pedestrians on top of cells and grid lines
        radius = max(4, int(round(cell_px * 0.30)))
        border_w = max(1, int(round(cell_px * 0.045)))

        for row, col in self.pedestrian_positions:
            r_int = int(row)
            c_int = int(col)
            cell_type = int(self.grid[r_int, c_int])

            if cell_type == CellType.WALL.value:
                bg = WALL_COLOR
            elif cell_type == CellType.OBSTACLE.value:
                bg = OBSTACLE_COLOR
            elif cell_type == CellType.EXIT.value:
                bg = EXIT_COLOR
            else:
                bg = FREE_COLOR

            center = (
                offset_x + c_int * cell_px + cell_px // 2,
                offset_y + r_int * cell_px + cell_px // 2,
            )

            pygame.draw.circle(surface, PEDESTRIAN_COLOR, center, radius)
            pygame.draw.circle(
                surface,
                self._pedestrian_border_color(bg),
                center,
                radius,
                width=border_w,
            )

    def run(self, on_step: Callable[[], ArrayLike] | None = None) -> None:
        pygame.init()

        try:
            window_size = (
                self.grid.shape[1] * self._px_cell,
                self.grid.shape[0] * self._px_cell,
            )
            screen = pygame.display.set_mode(window_size, pygame.RESIZABLE)
            pygame.display.set_caption("Cellular Automaton Grid")

            clock = pygame.time.Clock()
            running = True
            needs_redraw = True
            elapsed_since_step = 0
            evacuation_finished_elapsed: int | None = None

            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.type == pygame.VIDEORESIZE:
                        screen = pygame.display.set_mode(event.size, pygame.RESIZABLE)
                        needs_redraw = True

                if needs_redraw:
                    self.draw(screen)
                    pygame.display.flip()
                    needs_redraw = False

                frame_elapsed = clock.tick(30)
                elapsed_since_step += frame_elapsed
                if evacuation_finished_elapsed is not None:
                    evacuation_finished_elapsed += frame_elapsed

                if (
                    running
                    and on_step is not None
                    and evacuation_finished_elapsed is None
                ):
                    if elapsed_since_step >= SIMULATION_STEP_INTERVAL_MS:
                        self.set_pedestrian_positions(on_step())
                        elapsed_since_step %= SIMULATION_STEP_INTERVAL_MS
                        needs_redraw = True
                        if not self.pedestrian_positions.size:
                            evacuation_finished_elapsed = 0

                if (
                    evacuation_finished_elapsed is not None
                    and evacuation_finished_elapsed >= EVACUATION_FINISHED_DISPLAY_MS
                ):
                    running = False

        finally:
            pygame.quit()


def visualize_room(
    grid: ArrayLike,
    pedestrian_positions: ArrayLike | None = None,
    distances: ArrayLike | None = None,
    on_step: Callable[[], ArrayLike] | None = None,
) -> None:
    """Display arrays of cell classifications, pedestrian positions, and distances."""
    PygameVisualizer(
        grid,
        pedestrian_positions,
        distances,
    ).run(on_step)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize CA geometry")
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_FILE,
        help="Choose the geometry CSV file to visualize",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_argument_parser().parse_args(argv)
    geometry = load_geometry_csv(args.file)
    distance_map = DistanceMap(geometry)

    visualize_room(
        geometry,
        distances=distance_map.distance_map,
    )


if __name__ == "__main__":
    main()