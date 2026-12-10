import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap
from gp_ca_evacuation.experiments.recorder import SimulationResult
from gp_ca_evacuation.experiments.runner import run_simulation
from gp_ca_evacuation.geometry_io import load_geometry_csv
from gp_ca_evacuation.gp.baseline_trees import (
    compile_score_function,
    create_crowd_aware_tree,
    create_minimum_distance_tree,
)
from gp_ca_evacuation.visualization import visualize_room

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPTYROOM_GEOMETRY_FILE = PROJECT_ROOT / "data" / "emptyroom" / "emptyroom_geometry.csv"
CLASSROOM_GEOMETRY_FILE = PROJECT_ROOT / "data" / "classroom" / "classroom_geometry.csv"
DEBUG_LOG_FILE = PROJECT_ROOT / "logs" / "debug.log"

INITIAL_PEDESTRIAN_DENSITY = 0.05
BASELINE_SEED = 0
MAX_SIMULATION_STEPS = 1000


def _print_debug_paths(label: str, result: SimulationResult) -> None:
    DEBUG_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DEBUG_LOG_FILE.open("a", encoding="utf-8") as log_file:
        for step_index, metric in enumerate(result.metrics):
            print(f"{label} step={metric.step}", file=log_file)
            for pedestrian_id, path in result.trajectories.items():
                print(
                    f"  pedestrian={pedestrian_id} path={path[: step_index + 1]}",
                    file=log_file,
                )


def _print_distance_map(distance_map: np.ndarray) -> None:
    print("Distance map (weighted distance to nearest exit):")
    for row in distance_map:
        print(
            " ".join(
                f"{value:6.1f}" if np.isfinite(value) else "   inf"
                for value in row
            )
        )
    print("Legend: 500.0 = wall, inf = unreachable")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run evacuation simulations.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write each pedestrian's path at every step to debug.log.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Replay each simulation in a Pygame window.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_argument_parser().parse_args(argv)
    if args.debug:
        DEBUG_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        DEBUG_LOG_FILE.write_text("", encoding="utf-8")
    geometry = load_geometry_csv(CLASSROOM_GEOMETRY_FILE)
    distance_map = DistanceMap(geometry)
    if args.debug:
        _print_distance_map(distance_map.distance_map)
    free_cell_count = int(np.count_nonzero(geometry == CellType.FREE))
    pedestrian_count = int(free_cell_count * INITIAL_PEDESTRIAN_DENSITY)
    for label, score_func in (
        (
            "Minimum-distance",
            compile_score_function(create_minimum_distance_tree()),
        ),
        ("Crowd-aware", compile_score_function(create_crowd_aware_tree())),
    ):
        result = run_simulation(
            grid=geometry,
            num_pedestrians=pedestrian_count,
            score_func=score_func,
            seed=BASELINE_SEED,
            max_steps=MAX_SIMULATION_STEPS,
        )
        if args.debug:
            _print_debug_paths(label, result)
        if args.visualize:
            histories = list(result.trajectories.values())
            exit_positions = {
                tuple(position)
                for position in np.argwhere(geometry == CellType.EXIT)
            }
            frame_index = 0

            def next_positions() -> list[tuple[int, int]]:
                nonlocal frame_index
                frame_index += 1
                return [
                    history[min(frame_index, len(history) - 1)]
                    for history in histories
                    if not any(
                        position in exit_positions
                        for position in history[:frame_index]
                    )
                ]

            visualize_room(
                geometry,
                pedestrian_positions=[history[0] for history in histories],
                distances=distance_map.distance_map,
                on_step=next_positions,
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