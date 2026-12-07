import numpy as np
import pytest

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
    assert {pedestrian.position for pedestrian in simulation.pedestrians} == {
        (0, 1),
        (1, 1),
    }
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
