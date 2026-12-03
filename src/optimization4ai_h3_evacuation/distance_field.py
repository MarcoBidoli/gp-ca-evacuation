import heapq

import numpy as np


class DistanceMap:
    def __init__(self, grid, legend, lambda_factor=1.5, obstacle_value=500.0):
        if lambda_factor <= 1 or not np.isfinite(lambda_factor):
            raise ValueError(f"lambda_factor must be > 1, got {lambda_factor}")

        self.grid = np.asarray(grid)
        if self.grid.ndim != 2:
            raise ValueError(f"grid must be 2D, got {self.grid.ndim}D")

        self.legend = legend
        self.rows, self.cols = self.grid.shape
        self.lambda_factor = float(lambda_factor)
        self.obstacle_value = float(obstacle_value)
        self.distance_map = np.full(self.grid.shape, np.inf, dtype=np.float64)

        exit_code = self.legend["EXIT"]
        wall_code = self.legend.get("WALL")

        heap = []
        for r in range(self.rows):
            for c in range(self.cols):
                val = self.grid[r, c]
                if wall_code is not None and val == wall_code:
                    self.distance_map[r, c] = self.obstacle_value
                elif val == exit_code:
                    self.distance_map[r, c] = 1.0
                    heapq.heappush(heap, (1.0, r, c))

        self._propagate_distances(heap, wall_code)

    def _propagate_distances(self, heap, wall_code):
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
                if wall_code is not None and self.grid[nr, nc] == wall_code:
                    continue
                new_dist = current_dist + 1.0
                if new_dist < self.distance_map[nr, nc]:
                    self.distance_map[nr, nc] = new_dist
                    heapq.heappush(heap, (new_dist, nr, nc))

            for dr, dc in diag_dirs:
                nr, nc = row + dr, col + dc
                if not self._is_valid_position(nr, nc):
                    continue
                if wall_code is not None and self.grid[nr, nc] == wall_code:
                    continue
                new_dist = current_dist + self.lambda_factor
                if new_dist < self.distance_map[nr, nc]:
                    self.distance_map[nr, nc] = new_dist
                    heapq.heappush(heap, (new_dist, nr, nc))

    def _is_valid_position(self, row, col):
        return 0 <= row < self.rows and 0 <= col < self.cols

    def get_distance(self, coord):
        row, col = coord
        if self._is_valid_position(row, col):
            return float(self.distance_map[row, col])
        raise IndexError(f"({row}, {col}) out of bounds")
