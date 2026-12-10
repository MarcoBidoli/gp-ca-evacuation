from pathlib import Path

import numpy as np

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.experiments.runner import run_simulation
from gp_ca_evacuation.geometry_io import load_geometry_csv
from gp_ca_evacuation.gp.baseline import (
    crowd_aware_score,
    minimum_distance_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPTYROOM_GEOMETRY_FILE = PROJECT_ROOT / "data" / "emptyroom" / "emptyroom_geometry.csv"

INITIAL_PEDESTRIAN_DENSITY = 0.05
BASELINE_SEED = 0
MAX_SIMULATION_STEPS = 1000


def main() -> None:
    geometry = load_geometry_csv(EMPTYROOM_GEOMETRY_FILE)
    free_cell_count = int(np.count_nonzero(geometry == CellType.FREE))
    pedestrian_count = int(free_cell_count * INITIAL_PEDESTRIAN_DENSITY)
    for label, score_func in (
        ("Minimum-distance", minimum_distance_score),
        ("Crowd-aware", crowd_aware_score),
    ):
        result = run_simulation(
            grid=geometry,
            num_pedestrians=pedestrian_count,
            score_func=score_func,
            seed=BASELINE_SEED,
            max_steps=MAX_SIMULATION_STEPS,
        )
        final_metrics = result.metrics[-1]
        print(
            f"{label}: status={result.status}, "
            f"evacuation_time={result.evacuation_time}, "
            f"stranded_count={result.stranded_count}, "
            f"total_waiting_time={final_metrics.total_waiting_time}"
        )

if __name__ == "__main__":
    main()