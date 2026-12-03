import unittest

import numpy as np

from optimization4ai_h3_evacuation.cell_types import CellType, LEGEND
from optimization4ai_h3_evacuation.distance_field import DistanceMap


class DistanceMapTests(unittest.TestCase):
    def test_propagates_orthogonal_distances_without_crossing_walls(self):
        grid = np.array(
            [
                [CellType.EXIT, CellType.FREE, CellType.FREE],
                [CellType.WALL, CellType.WALL, CellType.FREE],
            ],
            dtype=np.uint8,
        )

        distance_map = DistanceMap(
            grid,
            LEGEND,
            lambda_factor=3.0,
        ).distance_map

        np.testing.assert_array_equal(
            distance_map,
            [
                [1.0, 2.0, 3.0],
                [500.0, 500.0, 4.0],
            ],
        )

    def test_uses_lambda_factor_for_diagonal_steps(self):
        grid = np.array(
            [
                [CellType.EXIT, CellType.FREE],
                [CellType.FREE, CellType.FREE],
            ],
            dtype=np.uint8,
        )

        distance_map = DistanceMap(
            grid,
            LEGEND,
            lambda_factor=1.5,
        ).distance_map

        np.testing.assert_array_equal(
            distance_map,
            [
                [1.0, 2.0],
                [2.0, 2.5],
            ],
        )

    def test_uses_the_nearest_of_multiple_exits(self):
        grid = np.array(
            [
                [
                    CellType.EXIT,
                    CellType.FREE,
                    CellType.FREE,
                    CellType.EXIT,
                    CellType.FREE,
                ]
            ],
            dtype=np.uint8,
        )

        distance_map = DistanceMap(grid, LEGEND).distance_map

        np.testing.assert_array_equal(
            distance_map,
            [[1.0, 2.0, 2.0, 1.0, 2.0]],
        )

    def test_marks_cells_separated_by_a_wall_as_unreachable(self):
        grid = np.array(
            [
                [CellType.EXIT, CellType.WALL, CellType.FREE],
                [CellType.FREE, CellType.WALL, CellType.FREE],
                [CellType.FREE, CellType.WALL, CellType.FREE],
            ],
            dtype=np.uint8,
        )

        distance_map = DistanceMap(grid, LEGEND).distance_map

        np.testing.assert_array_equal(
            distance_map,
            [
                [1.0, 500.0, np.inf],
                [2.0, 500.0, np.inf],
                [3.0, 500.0, np.inf],
            ],
        )


if __name__ == "__main__":
    unittest.main()
