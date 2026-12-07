import numpy as np
import pygame

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap
from gp_ca_evacuation.visualization import (
    CELL_COLORS,
    PEDESTRIAN_COLOR,
    PygameVisualizer,
    main,
)


def test_pygame_visualizer_draws_grid_distances_and_array_positions() -> None:
    grid = np.array(
        [
            [CellType.EXIT, CellType.WALL],
            [CellType.FREE, CellType.FREE],
        ],
        dtype=np.uint8,
    )
    distances = DistanceMap(grid).distance_map
    visualizer = PygameVisualizer(
        grid,
        np.array([[1, 1]], dtype=np.int64),
        distances,
        cell_size=12,
    )
    surface = pygame.Surface((24, 24))

    visualizer.draw(surface)

    assert surface.get_at((10, 10))[:3] == CELL_COLORS[CellType.EXIT]
    assert surface.get_at((22, 10))[:3] == CELL_COLORS[CellType.WALL]
    assert surface.get_at((18, 18))[:3] == PEDESTRIAN_COLOR


def test_visualizer_cli_loads_geometry_and_computes_distances(
    tmp_path, monkeypatch
) -> None:
    geometry = np.array(
        [[CellType.EXIT, CellType.FREE, CellType.WALL]],
        dtype=np.uint8,
    )
    geometry_path = tmp_path / "geometry.csv"
    np.savetxt(geometry_path, geometry, delimiter=",", fmt="%d")
    captured = {}

    def capture_visualization(grid, pedestrian_positions=None, distances=None):
        captured["grid"] = grid
        captured["pedestrian_positions"] = pedestrian_positions
        captured["distances"] = distances

    monkeypatch.setattr(
        "gp_ca_evacuation.visualization.visualize_room",
        capture_visualization,
    )
    main(["--file", str(geometry_path)])

    np.testing.assert_array_equal(captured["grid"], geometry)
    assert captured["pedestrian_positions"] is None
    np.testing.assert_array_equal(
        captured["distances"],
        DistanceMap(geometry).distance_map,
    )
