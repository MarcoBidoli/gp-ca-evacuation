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


def test_pygame_visualizer_draws_grid_distances_and_array_positions(
    monkeypatch,
) -> None:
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
    font_sizes = []
    pygame_font = pygame.font.Font

    def create_font(path, size):
        font_sizes.append(size)
        return pygame_font(path, 1)

    monkeypatch.setattr(pygame.font, "Font", create_font)

    visualizer.draw(surface)

    assert surface.get_at((1, 1))[:3] == CELL_COLORS[CellType.EXIT]
    assert surface.get_at((13, 1))[:3] == CELL_COLORS[CellType.WALL]
    assert surface.get_at((18, 18))[:3] == PEDESTRIAN_COLOR
    assert font_sizes == [20]


def test_default_window_uses_double_cell_size(monkeypatch) -> None:
    grid = np.zeros((2, 3), dtype=np.uint8)
    visualizer = PygameVisualizer(grid)
    window_sizes = []
    monkeypatch.setattr(pygame, "init", lambda: None)
    monkeypatch.setattr(pygame, "quit", lambda: None)
    monkeypatch.setattr(
        pygame.display,
        "set_mode",
        lambda size: window_sizes.append(size) or object(),
    )
    monkeypatch.setattr(pygame.display, "set_caption", lambda caption: None)
    monkeypatch.setattr(pygame.display, "flip", lambda: None)
    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [pygame.event.Event(pygame.QUIT)],
    )

    class Clock:
        def tick(self, fps):
            pass

    monkeypatch.setattr(pygame.time, "Clock", Clock)
    monkeypatch.setattr(visualizer, "draw", lambda surface: None)

    visualizer.run()

    assert window_sizes == [(96, 64)]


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
