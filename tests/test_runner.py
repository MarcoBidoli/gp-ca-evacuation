import numpy as np

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.experiments.runner import run_simulation
from gp_ca_evacuation.gp.baseline import (
    crowd_aware_score,
    minimum_distance_score,
)


def test_runner_reuses_seed_for_baseline_placements_and_records_completion():
    grid = np.array([[CellType.EXIT, CellType.FREE, CellType.FREE]])

    minimum_result = run_simulation(
        grid=grid,
        num_pedestrians=1,
        score_func=minimum_distance_score,
        seed=17,
        max_steps=10,
    )
    crowd_result = run_simulation(
        grid=grid,
        num_pedestrians=1,
        score_func=crowd_aware_score,
        seed=17,
        max_steps=10,
    )

    assert minimum_result.trajectories[0][0] == crowd_result.trajectories[0][0]
    assert minimum_result.status == "completed"
    assert crowd_result.status == "completed"
    assert minimum_result.evacuation_time is not None
    assert crowd_result.evacuation_time is not None
    assert minimum_result.stranded_count == 0
    assert crowd_result.stranded_count == 0


def test_runner_reports_stranded_pedestrians_at_step_limit():
    grid = np.array(
        [
            [CellType.EXIT, CellType.WALL, CellType.WALL],
            [CellType.WALL, CellType.WALL, CellType.WALL],
            [CellType.WALL, CellType.WALL, CellType.FREE],
        ]
    )

    result = run_simulation(
        grid=grid,
        num_pedestrians=1,
        score_func=minimum_distance_score,
        seed=5,
        max_steps=2,
    )

    assert result.status == "step_limit_reached"
    assert result.evacuation_time is None
    assert result.stranded_count == 1
    assert [metric.step for metric in result.metrics] == [0, 1, 2]
    assert result.metrics[-1].average_waiting_time == 2.0
    assert result.metrics[-1].total_waiting_time == 2
