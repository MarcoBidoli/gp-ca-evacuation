import numpy as np
import pytest

from gp_ca_evacuation.ca_simulation.pedestrian import Pedestrian
from gp_ca_evacuation.ca_simulation.simulation import CAFloorSimulation
from gp_ca_evacuation.cell_types import CellType


def test_place_pedestrians_uses_free_cells_by_default_without_changing_geometry():
    grid = np.array(
        [
            [CellType.EXIT, CellType.FREE, CellType.WALL],
            [CellType.OBSTACLE, CellType.FREE, CellType.PEDESTRIAN],
        ],
        dtype=np.uint8,
    )
    original_grid = grid.copy()
    simulation = CAFloorSimulation(grid, rng=np.random.default_rng(7))

    simulation.place_pedestrians(2)

    assert len(simulation.pedestrians) == 2
    assert len({pedestrian.position for pedestrian in simulation.pedestrians}) == 2
    assert {
        pedestrian.position for pedestrian in simulation.pedestrians
    } <= {(0, 1), (1, 1), (1, 2)}
    assert simulation.floor_map.get_cell_type((1, 2)) == CellType.FREE
    np.testing.assert_array_equal(grid, original_grid)


def test_place_pedestrians_converts_predefined_cells_before_placement():
    grid = np.array(
        [[CellType.EXIT, CellType.PEDESTRIAN, CellType.FREE]],
        dtype=np.uint8,
    )
    original_grid = grid.copy()
    simulation = CAFloorSimulation(grid, rng=np.random.default_rng(0))

    simulation.place_pedestrians(2)

    assert {pedestrian.position for pedestrian in simulation.pedestrians} == {
        (0, 1),
        (0, 2),
    }
    assert simulation.floor_map.get_cell_type((0, 1)) == CellType.FREE
    np.testing.assert_array_equal(grid, original_grid)


def test_place_pedestrians_accepts_custom_cell_types():
    grid = np.array(
        [[CellType.EXIT, CellType.FREE, CellType.OBSTACLE, CellType.FREE]],
        dtype=np.uint8,
    )
    allowed_cell_types = [CellType.FREE, CellType.OBSTACLE]
    simulation = CAFloorSimulation(grid, rng=np.random.default_rng(23))

    simulation.place_pedestrians(2, allowed_cell_types)

    # Checks that the two pedestrians occupy distinct cells rather than stacking on the same tile if instead 
    # assert len(simulation.pedestrians) == 2
    assert len(set(pedestrian.position for pedestrian in simulation.pedestrians)) == 2

    assert all(
        simulation.floor_map.get_cell_type(pedestrian.position)
        in allowed_cell_types
        for pedestrian in simulation.pedestrians
    )




def test_place_pedestrians_is_seed_reproducible():
    grid = np.array(
        [[CellType.EXIT, CellType.FREE, CellType.OBSTACLE, CellType.FREE]],
        dtype=np.uint8,
    )
    allowed_cell_types = [CellType.FREE, CellType.OBSTACLE]
    simulations = [
        CAFloorSimulation(grid, rng=np.random.default_rng(23))
        for _ in range(2)
    ]

    simulations[0].place_pedestrians(2, allowed_cell_types)
    simulations[1].place_pedestrians(2, allowed_cell_types)

    first_sim_positions = [pedestrian.position for pedestrian in simulations[0].pedestrians]
    second_sim_positions = [
        pedestrian.position for pedestrian in simulations[1].pedestrians
    ]
    assert first_sim_positions == second_sim_positions


def test_adding_pedestrian_with_place_and_load_methods_yields_same_result():
    grid = np.full((2, 2), CellType.FREE, dtype=np.uint8)

    placed_simulation = CAFloorSimulation(grid.copy(), rng=np.random.default_rng(23))
    placed_simulation.place_pedestrians(1)

    placed_pos = placed_simulation.pedestrians[0].position

    loaded_grid = grid.copy()
    loaded_grid[placed_pos] = CellType.PEDESTRIAN
    loaded_simulation = CAFloorSimulation(
        loaded_grid,
        rng=np.random.default_rng(23),
        load_existing_pedestrians=True,
    )

    assert [p.position for p in placed_simulation.pedestrians] == [
        p.position for p in loaded_simulation.pedestrians
    ]


def test_place_pedestrians_rejects_insufficient_capacity_without_partial_changes():
    grid = np.array([[CellType.EXIT, CellType.FREE, CellType.FREE]], dtype=np.uint8)
    simulation = CAFloorSimulation(grid, rng=np.random.default_rng(5))
    simulation.place_pedestrians(1)
    already_placed = simulation.pedestrians.copy()

    with pytest.raises(
        ValueError,
        match="Cannot place 2 pedestrians in 1 eligible cells",
    ):
        simulation.place_pedestrians(2)

    assert simulation.pedestrians == already_placed

# personal note: runs the same test function multiple times, once for each set of input values you provide—reporting each run as its own test case
@pytest.mark.parametrize(
    "pedestrian_positions",
    [
        [],
        [(0, 1)],
        [(0, 0), (1, 2), (2, 1)],
    ],
)
def test_constructor_loads_prepopulated_pedestrians_when_enabled(
    pedestrian_positions: list[tuple[int, int]],
):
    grid = np.full((3, 3), CellType.FREE, dtype=np.uint8)
    for position in pedestrian_positions:
        grid[position] = CellType.PEDESTRIAN
    original_grid = grid.copy()

    simulation = CAFloorSimulation(grid, load_existing_pedestrians=True)

    assert [pedestrian.id for pedestrian in simulation.pedestrians] == list(
        range(len(pedestrian_positions))
    )
    assert [pedestrian.position for pedestrian in simulation.pedestrians] == (
        pedestrian_positions
    )
    assert all(
        simulation.floor_map.get_cell_type(position) == CellType.FREE
        for position in pedestrian_positions
    )
    np.testing.assert_array_equal(grid, original_grid)

def test_load_pedestrians_from_grid_adds_only_new_positions_without_duplicates():
    grid = np.full((3, 3), CellType.FREE, dtype=np.uint8)
    grid[(0, 1)] = CellType.PEDESTRIAN
    grid[(1, 2)] = CellType.PEDESTRIAN

    simulation = CAFloorSimulation(grid, load_existing_pedestrians=True)
    initial_pedestrians = [
        (pedestrian.id, pedestrian.position)
        for pedestrian in simulation.pedestrians
    ]
    assert initial_pedestrians == [(0, (0, 1)), (1, (1, 2))]

    # Add two new pedestrian cells after initial construction
    simulation.floor_map.grid[(2, 0)] = CellType.PEDESTRIAN
    simulation.floor_map.grid[(2, 2)] = CellType.PEDESTRIAN

    simulation.load_pedestrians_from_grid()

    assert [
        (pedestrian.id, pedestrian.position)
        for pedestrian in simulation.pedestrians
    ] == [
        (0, (0, 1)),
        (1, (1, 2)),
        (2, (2, 0)),
        (3, (2, 2)),
    ]
    assert len(set(pedestrian.position for pedestrian in simulation.pedestrians)) == 4


def test_constructor_does_not_load_prepopulated_pedestrians_by_default():
    grid = np.array([[CellType.PEDESTRIAN, CellType.FREE]], dtype=np.uint8)

    simulation = CAFloorSimulation(grid)

    assert simulation.pedestrians == []

def test_step_moves_toward_exit_from_boundary():
    grid = np.array(
        [
            [CellType.EXIT, CellType.FREE, CellType.FREE],
            [CellType.WALL, CellType.FREE, CellType.PEDESTRIAN],
        ],
        dtype=np.uint8,
    )
    simulation = CAFloorSimulation(
        grid,
        load_existing_pedestrians=True,
        rng=np.random.default_rng(0),
    )
    pedestrian = simulation.pedestrians[0]
    pedestrian.cumulative_waiting_time = 2

    simulation.step()

    assert pedestrian.position == (0, 1)
    assert pedestrian.path == [(1, 2), (0, 1)]
    assert pedestrian.cumulative_waiting_time == 2
    assert not pedestrian.evacuated


def test_pedestrian_path_starts_with_initial_position():
    pedestrian = Pedestrian(id=0, position=(1, 1))

    assert pedestrian.path == [(1, 1)]


def test_step_stays_when_no_neighbor_improves_the_distance():
    grid = np.full((3, 3), CellType.WALL, dtype=np.uint8)
    grid[1, 1] = CellType.FREE
    simulation = CAFloorSimulation(grid)
    pedestrian = Pedestrian(id=0, position=(1, 1))
    simulation.pedestrians.append(pedestrian)

    simulation.step()

    assert pedestrian.position == (1, 1)
    assert pedestrian.path == [(1, 1), (1, 1)]
    assert pedestrian.cumulative_waiting_time == 1
    simulation.step()
    assert pedestrian.cumulative_waiting_time == 2


def test_custom_score_can_choose_a_candidate_with_negative_geodesic_progress():
    grid = np.full((5, 5), CellType.FREE, dtype=np.uint8)
    grid[2, 0] = CellType.EXIT
    grid[2, 2] = CellType.PEDESTRIAN
    seen_delta_s: list[float] = []

    def prefer_backtracking(
        delta_s: float,
        density_local: float,
        density_exit: float,
        t_wait: float,
    ) -> float:
        seen_delta_s.append(delta_s)
        return -delta_s

    simulation = CAFloorSimulation(
        grid,
        rng=np.random.default_rng(0),
        score_func=prefer_backtracking,
        load_existing_pedestrians=True,
    )
    pedestrian = simulation.pedestrians[0]
    starting_distance = simulation.floor_map.get_distance(pedestrian.position)

    simulation.step()

    assert any(delta_s < 0 for delta_s in seen_delta_s)
    assert simulation.floor_map.get_distance(pedestrian.position) > starting_distance


def test_step_does_not_record_pedestrian_after_evacuation():
    grid = np.array(
        [[CellType.EXIT, CellType.FREE, CellType.PEDESTRIAN]],
        dtype=np.uint8,
    )
    simulation = CAFloorSimulation(
        grid,
        load_existing_pedestrians=True,
        rng=np.random.default_rng(0),
    )
    pedestrian = simulation.pedestrians[0]

    simulation.step()
    assert pedestrian.position == (0, 1)
    assert pedestrian.path == [(0, 2), (0, 1)]

    simulation.step()

    assert pedestrian.position == (0, 0)
    assert pedestrian.evacuated
    assert pedestrian.path == [(0, 2), (0, 1)]


@pytest.mark.parametrize(
    ("seed", "expected_position"),
    [
        (2, (0, 1)),
        (1, (0, 2)),
    ],
)
def test_step_applies_overtaking_probability_on_obstacles(
    seed: int,
    expected_position: tuple[int, int],
):
    grid = np.array(
        [[CellType.EXIT, CellType.OBSTACLE, CellType.PEDESTRIAN]],
        dtype=np.uint8,
    )
    simulation = CAFloorSimulation(
        grid,
        load_existing_pedestrians=True,
        rng=np.random.default_rng(seed),
    )
    pedestrian = simulation.pedestrians[0]

    simulation.step()

    assert pedestrian.position == expected_position


def test_step_random_slowdown_keeps_pedestrian_stationary():
    grid = np.array(
        [[CellType.EXIT, CellType.FREE, CellType.PEDESTRIAN]],
        dtype=np.uint8,
    )
    simulation = CAFloorSimulation(
        grid,
        load_existing_pedestrians=True,
        rng=np.random.default_rng(34),
    )
    pedestrian = simulation.pedestrians[0]

    simulation.step()

    assert pedestrian.position == (0, 2)
    assert pedestrian.cumulative_waiting_time == 1


def test_step_resolves_target_conflicts_reproducibly_without_overlap():
    grid = np.array(
        [
            [CellType.FREE, CellType.EXIT, CellType.FREE]
        ],
        dtype=np.uint8
    )
    simulations = [
        CAFloorSimulation(grid, rng=np.random.default_rng(7))
        for _ in range(2)
    ]
    for simulation in simulations:
        simulation.pedestrians.extend(
            [
                Pedestrian(id=0, position=(0, 0)),
                Pedestrian(id=1, position=(0, 2)),
            ]
        )

    for simulation in simulations:
        simulation.step()

    positions = [
        [pedestrian.position for pedestrian in simulation.pedestrians]
        for simulation in simulations
    ]
    assert positions[0] == positions[1]
    assert sum(pedestrian.evacuated for pedestrian in simulations[0].pedestrians) == 1
    assert sum(
        pedestrian.cumulative_waiting_time
        for pedestrian in simulations[0].pedestrians
    ) == 1
    assert len(set(positions[0])) == 2
    assert simulations[0].last_blocked_ratio == 0.5


def test_step_allows_moves_into_cells_vacated_during_the_same_step():
    grid = np.array(
        [
            [CellType.EXIT, CellType.PEDESTRIAN, CellType.PEDESTRIAN]
        ],
        dtype=np.uint8,
    )
    simulation = CAFloorSimulation(
        grid,
        load_existing_pedestrians=True,
        rng=np.random.default_rng(0),
    )

    simulation.step()

    assert [pedestrian.position for pedestrian in simulation.pedestrians] == [
        (0, 0),
        (0, 1),
    ]
    assert [pedestrian.evacuated for pedestrian in simulation.pedestrians] == [
        True,
        False,
    ]
