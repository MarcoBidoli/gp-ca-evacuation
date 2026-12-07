"""Weighted shortest-path distances from exit cells across a grid."""

import heapq
from collections.abc import Collection

import numpy as np
from numpy.typing import ArrayLike

from gp_ca_evacuation.cell_types import CellType


class DistanceMap:
    """Compute and expose the shortest distance from every cell to an exit."""

    def __init__(
        self,
        grid: ArrayLike,
        lambda_factor: float = 1.5,
        wall_value: float = 500.0,
    ) -> None:
        if lambda_factor <= 1 or not np.isfinite(lambda_factor):
            raise ValueError(f"lambda_factor must be > 1, got {lambda_factor}")

        self.grid = np.asarray(grid)
        if self.grid.ndim != 2:
            raise ValueError(f"grid must be 2D, got {self.grid.ndim}D")

        self.rows, self.cols = self.grid.shape
        self.lambda_factor = float(lambda_factor)
        self.wall_value = float(wall_value)
        self.distance_map = np.full(
            self.grid.shape,
            np.inf,
            dtype=np.float64,
        )

        heap = []
        for r in range(self.rows):
            for c in range(self.cols):
                val = self.grid[r, c]
                if val == CellType.WALL.value:
                    self.distance_map[r, c] = self.wall_value
                elif val == CellType.EXIT.value:
                    self.distance_map[r, c] = 1.0
                    heapq.heappush(heap, (1.0, r, c))

        self._propagate_distances(heap)

    def _propagate_distances(
        self,
        heap: list[tuple[float, int, int]],
    ) -> None:
        ortho_dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        diag_dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]

        while heap:
            current_dist, row, col = heapq.heappop(heap)
            if current_dist > self.distance_map[row, col]:
                continue

            for dr, dc in ortho_dirs:
                nr, nc = row + dr, col + dc
                if not self._is_valid_position(nr, nc):
                    continue
                if self.grid[nr, nc] == CellType.WALL.value:
                    continue
                new_dist = current_dist + 1.0
                if new_dist < self.distance_map[nr, nc]:
                    self.distance_map[nr, nc] = new_dist
                    heapq.heappush(heap, (new_dist, nr, nc))

            for dr, dc in diag_dirs:
                nr, nc = row + dr, col + dc
                if not self._is_valid_position(nr, nc):
                    continue
                if self.grid[nr, nc] == CellType.WALL.value:
                    continue
                if (
                    self.grid[row + dr, col] == CellType.WALL.value
                    or self.grid[row, col + dc] == CellType.WALL.value
                ):
                    continue
                new_dist = current_dist + self.lambda_factor
                if new_dist < self.distance_map[nr, nc]:
                    self.distance_map[nr, nc] = new_dist
                    heapq.heappush(heap, (new_dist, nr, nc))

    def _is_valid_position(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def get_cell_type(self, coord: tuple[int, int]) -> CellType:
        row, col = coord
        if self._is_valid_position(row, col):
            return CellType(int(self.grid[row, col]))
        raise IndexError(f"({row}, {col}) out of bounds")

    def get_coordinates_for_cell_types(
        self,
        cell_types: Collection[CellType],
    ) -> list[tuple[int, int]]:
        cell_values = [cell_type.value for cell_type in cell_types]
        matching_coordinates = np.argwhere(np.isin(self.grid, cell_values))
        return [
            (int(row), int(col))
            for row, col in matching_coordinates
        ]

    def get_distance(self, coord: tuple[int, int]) -> float:
        row, col = coord
        if self._is_valid_position(row, col):
            return float(self.distance_map[row, col])
        raise IndexError(f"({row}, {col}) out of bounds")
