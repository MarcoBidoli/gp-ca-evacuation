import numpy as np

from gp_ca_evacuation.ca_simulation.features import extract_features
from gp_ca_evacuation.ca_simulation.pedestrian import Pedestrian
from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap


def test_extract_features_returns_progress_density_and_cumulative_wait():
    grid = np.full((3, 4), CellType.FREE, dtype=np.uint8)
    grid[0, 0] = CellType.EXIT
    distance_map = DistanceMap(grid)
    pedestrian = Pedestrian(
        id=0,
        position=(1, 2),
        cumulative_waiting_time=4,
    )
    active_positions = {(1, 2), (0, 1)} # representing pedestrians not evacuated yet

    delta_s, density_local, density_exit, t_wait = extract_features(
        pedestrian=pedestrian,
        candidate=(1, 1),
        active_positions=active_positions,
        exit_positions=[(0, 0)],
        distance_map=distance_map,
    )

    assert delta_s == (
        distance_map.get_distance((1, 2)) - distance_map.get_distance((1, 1))
    )
    assert density_local == 2 / 8
    assert density_exit == 1 / 3
    assert t_wait == 4.0


def test_extract_features_returns_zero_progress_between_unreachable_cells():
    grid = np.array(
        [[CellType.EXIT, CellType.WALL, CellType.FREE, CellType.FREE]],
        dtype=np.uint8,
    )
    distance_map = DistanceMap(grid)
    pedestrian = Pedestrian(id=0, position=(0, 2))

    features = extract_features(
        pedestrian=pedestrian,
        candidate=(0, 3),
        active_positions={(0, 2)},
        exit_positions=[(0, 0)],
        distance_map=distance_map,
    )

    assert features[0] == 0.0
