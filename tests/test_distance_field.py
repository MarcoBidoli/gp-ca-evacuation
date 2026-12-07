import unittest

import numpy as np

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap


class DistanceMapTests(unittest.TestCase):
    def test_exposes_cell_types_and_matching_coordinates(self):
        grid = np.array(
            [
                [CellType.EXIT, CellType.FREE, CellType.OBSTACLE],
                [CellType.WALL, CellType.FREE, CellType.PEDESTRIAN],
            ],
            dtype=np.uint8,
        )
        distance_map = DistanceMap(grid)

        self.assertEqual(distance_map.get_cell_type((0, 2)), CellType.OBSTACLE)
        self.assertEqual(
            distance_map.get_coordinates_for_cell_types(
                [CellType.FREE, CellType.OBSTACLE]
            ),
            [(0, 1), (0, 2), (1, 1)],
        )

    def test_cell_type_lookup_rejects_out_of_bounds_coordinates(self):
        distance_map = DistanceMap(np.array([[CellType.FREE]], dtype=np.uint8))

        with self.assertRaises(IndexError):
            distance_map.get_cell_type((1, 0))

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

        distance_map = DistanceMap(grid).distance_map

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

        distance_map = DistanceMap(grid).distance_map

        np.testing.assert_array_equal(
            distance_map,
            [
                [1.0, 500.0, np.inf],
                [2.0, 500.0, np.inf],
                [3.0, 500.0, np.inf],
            ],
        )

    def test_impassable_diagonal_wall_fix_reroutes_around_single_corner_wall(self):
        """Diagonal movement across a wall corner must be blocked, forcing a long orthogonal route"""
        grid = np.array(
            [
                [CellType.EXIT, CellType.WALL],
                [CellType.FREE, CellType.FREE],
            ],
            dtype=np.uint8
        )

        distance_map = DistanceMap(grid, lambda_factor=1.5).distance_map

        # WITHOUT corner fix: (0,0) -> (1,1) diagonally would be 1.0 + 1.5 = 2.5
        # WITH corner fix: diagonal (0,0) -> (1,1) is blocked by (0,1) WALL.
        # Path MUST go (0,0) -> (1,0) [2.0] -> (1,1) [3.0].
        np.testing.assert_array_equal(
            distance_map,
            [
                [1.0, 500.0],
                [2.0, 3.0]
            ]
        )

    def test_impassable_diagonal_wall_fix_blocks_touching_wall_corners(self):
        """Diagonal movement between two touching wall corners must be completely blocked."""
        grid = np.array(
            [
                [CellType.EXIT, CellType.WALL],
                [CellType.WALL, CellType.FREE]
            ],
            dtype=np.uint8
        )

        distance_map = DistanceMap(grid).distance_map

        # (1,1) cannot step diagonally to (0,0) because both (0,1) and (1,0) are WALLs.
        np.testing.assert_array_equal(
            distance_map,
            [
                [1.0, 500.0],
                [500.0, np.inf]
            ]
        )


if __name__ == "__main__":
    unittest.main()
