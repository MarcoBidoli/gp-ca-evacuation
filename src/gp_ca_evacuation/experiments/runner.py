import numpy as np
from numpy.typing import ArrayLike

from gp_ca_evacuation.ca_simulation.simulation import CAFloorSimulation
from gp_ca_evacuation.experiments.recorder import (
    SimulationRecorder,
    SimulationResult,
)
from gp_ca_evacuation.gp.baseline import ScoreFunction


def run_simulation(
    grid: ArrayLike,
    num_pedestrians: int | None,
    score_func: ScoreFunction,
    seed: int,
    max_steps: int = 500,
) -> SimulationResult:
    rng = np.random.default_rng(seed)
    simulation = CAFloorSimulation(
        grid=grid,
        rng=rng,
        score_func=score_func,
    )
    if num_pedestrians is None:
        simulation.load_pedestrians_from_grid(grid)
    else:
        simulation.place_pedestrians(num_pedestrians)
    recorder = SimulationRecorder(simulation)
    recorder.record(step=0)

    for step in range(1, max_steps + 1):
        if all(pedestrian.evacuated for pedestrian in simulation.pedestrians):
            break
        simulation.step()
        recorder.record(step=step)

    return recorder.get_results(seed=seed)
