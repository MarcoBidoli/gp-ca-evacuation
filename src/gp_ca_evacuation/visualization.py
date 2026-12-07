"""Pygame visualization for cellular-automaton room maps."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pygame
from numpy.typing import ArrayLike, NDArray

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap
from gp_ca_evacuation.geometry_io import load_geometry_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILE = PROJECT_ROOT / "data" / "h3" / "h3_geometry.csv"
CELL_SIZE = 32
CELL_COLORS = {
    CellType.FREE.value: (255, 255, 255),
    CellType.WALL.value: (0, 0, 0),
    CellType.OBSTACLE.value: (255, 165, 0),
    CellType.EXIT.value: (50, 205, 50),
    CellType.PEDESTRIAN.value: (30, 144, 255),
}
GRID_COLOR = (0, 191, 255)
PEDESTRIAN_COLOR = (0, 0, 255)


class PygameVisualizer:
    """Render a grid and pedestrian positions without depending on CA objects."""

    def __init__(
        self,
        grid: ArrayLike,
        pedestrian_positions: ArrayLike | None = None,
        distances: ArrayLike | None = None,
        cell_size: int = CELL_SIZE,
    ) -> None:
        self.grid = np.asarray(grid).copy()
        if self.grid.ndim != 2 or not self.grid.size:
            raise ValueError("Grid must be a non-empty 2D array.")
        if not np.isin(self.grid, list(CELL_COLORS)).all():
            raise ValueError("Grid contains invalid cell values.")
        cell_size = int(cell_size)
        if cell_size <= 0:
            raise ValueError("cell_size must be greater than zero.")
        self.cell_size = cell_size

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

        self.pedestrian_positions = np.asarray(sorted(set(positions)), dtype=np.int64)
        if self.pedestrian_positions.size and (
            (self.pedestrian_positions[:, 0] < 0).any()
            or (self.pedestrian_positions[:, 0] >= self.grid.shape[0]).any()
            or (self.pedestrian_positions[:, 1] < 0).any()
            or (self.pedestrian_positions[:, 1] >= self.grid.shape[1]).any()
        ):
            raise ValueError("Pedestrian position is outside the grid.")

        self.distances: NDArray[np.float64] | None = None
        if distances is not None:
            self.distances = np.asarray(distances, dtype=np.float64)
            if self.distances.shape != self.grid.shape:
                raise ValueError("Distance map dimensions must match the grid.")

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the grid, distances, and pedestrians onto a Pygame surface."""
        font = None
        if self.distances is not None:
            if not pygame.font.get_init():
                pygame.font.init()
            font = pygame.font.Font(None, max(20, self.cell_size // 2))

        for row in range(self.grid.shape[0]):
            for col in range(self.grid.shape[1]):
                cell_type = int(self.grid[row, col])
                rect = pygame.Rect(
                    col * self.cell_size,
                    row * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                )
                pygame.draw.rect(surface, CELL_COLORS[cell_type], rect)
                if font is not None:
                    color = (255, 255, 255) if cell_type == CellType.WALL else (0, 0, 0)
                    label = font.render(f"{self.distances[row, col]:g}", True, color)
                    surface.blit(label, label.get_rect(center=rect.center))
                pygame.draw.rect(surface, GRID_COLOR, rect, width=1)

        for row, col in self.pedestrian_positions:
            pygame.draw.circle(
                surface,
                PEDESTRIAN_COLOR,
                (
                    int(col * self.cell_size + self.cell_size / 2),
                    int(row * self.cell_size + self.cell_size / 2),
                ),
                max(2, self.cell_size // 3),
            )

    def run(self) -> None:
        """Open a window and render until the user closes it."""
        pygame.init()
        try:
            screen = pygame.display.set_mode(
                (
                    self.grid.shape[1] * self.cell_size,
                    self.grid.shape[0] * self.cell_size,
                )
            )
            pygame.display.set_caption("Cellular Automaton Grid")
            clock = pygame.time.Clock()
            running = True
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        running = False
                self.draw(screen)
                pygame.display.flip()
                clock.tick(30)
        finally:
            pygame.quit()


def visualize_room(
    grid: ArrayLike,
    pedestrian_positions: ArrayLike | None = None,
    distances: ArrayLike | None = None,
) -> None:
    """Display arrays of cell classifications, pedestrian positions, and distances."""
    PygameVisualizer(grid, pedestrian_positions, distances).run()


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
    visualize_room(geometry, distances=distance_map.distance_map)


if __name__ == "__main__":
    main()
