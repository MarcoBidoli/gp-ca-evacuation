import numpy as np

from gp_ca_evacuation.ca_simulation.simulation import CAFloorSimulation
from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.experiments.recorder import SimulationRecorder


def test_recorder_captures_metrics_and_final_exit_position():
    grid = np.array([[CellType.EXIT, CellType.FREE, CellType.PEDESTRIAN]])
    simulation = CAFloorSimulation(
        grid,
        rng=np.random.default_rng(0),
        load_existing_pedestrians=True,
    )
    recorder = SimulationRecorder(simulation)
    recorder.record(step=0)

    simulation.step()
    recorder.record(step=1)
    simulation.step()
    recorder.record(step=2)

    result = recorder.get_results(seed=7)

    assert result.status == "completed"
    assert result.evacuation_time == 2
    assert result.stranded_count == 0
    assert result.seed == 7
    assert result.trajectories == {0: [(0, 2), (0, 1), (0, 0)]}
    assert [metric.step for metric in result.metrics] == [0, 1, 2]
    assert [metric.evacuated_count for metric in result.metrics] == [0, 0, 1]
    assert [metric.remaining_count for metric in result.metrics] == [1, 1, 0]
    assert [metric.evacuation_percentage for metric in result.metrics] == [
        0.0,
        0.0,
        100.0,
    ]
    assert [metric.blocked_ratio for metric in result.metrics] == [0.0, 0.0, 0.0]
    assert [metric.average_distance_to_exit for metric in result.metrics] == [
        3.0,
        2.0,
        0.0,
    ]


def test_recorder_records_blocked_ratio_for_stationary_and_empty_steps():
    grid = np.full((3, 3), CellType.WALL)
    grid[1, 1] = CellType.PEDESTRIAN
    simulation = CAFloorSimulation(grid, load_existing_pedestrians=True)
    recorder = SimulationRecorder(simulation)
    recorder.record(step=0)

    simulation.step()
    recorder.record(step=1)

    empty_simulation = CAFloorSimulation(np.array([[CellType.EXIT]]))
    empty_simulation.step()
    empty_recorder = SimulationRecorder(empty_simulation)
    empty_recorder.record(step=1)

    assert recorder.metrics[0].blocked_ratio == 0.0
    assert recorder.metrics[1].blocked_ratio == 1.0
    assert empty_recorder.metrics[0].blocked_ratio == 0.0
