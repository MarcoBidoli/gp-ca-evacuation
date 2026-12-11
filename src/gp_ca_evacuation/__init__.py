import argparse
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import numpy as np
from deap import tools

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap
from gp_ca_evacuation.experiments.recorder import SimulationResult
from gp_ca_evacuation.experiments.runner import run_simulation
from gp_ca_evacuation.geometry_io import load_geometry_csv
from gp_ca_evacuation.gp.baseline import ScoreFunction
from gp_ca_evacuation.gp.baseline_trees import (
    compile_score_function,
    create_crowd_aware_tree,
    create_minimum_distance_tree,
    load_tree,
    save_tree,
)
from gp_ca_evacuation.gp.evaluation import EvaluationConfig
from gp_ca_evacuation.gp.evolution import run_evolution
from gp_ca_evacuation.visualization import visualize_room

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPTYROOM_GEOMETRY_FILE = PROJECT_ROOT / "data" / "emptyroom" / "emptyroom_geometry.csv"
CLASSROOM_GEOMETRY_FILE = PROJECT_ROOT / "data" / "classroom" / "classroom_geometry.csv"
H3_GEOMETRY_FILE = PROJECT_ROOT / "data" / "h3" / "h3_geometry.csv"
DEFAULT_TREE_FILE = PROJECT_ROOT / "results" / "best_tree.txt"
DEBUG_LOG_FILE = PROJECT_ROOT / "logs" / "debug.log"

INITIAL_PEDESTRIAN_DENSITY = 0.10
BASELINE_SEED = 0
MAX_SIMULATION_STEPS = 500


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


def _run_and_report(
    label: str,
    score_func: ScoreFunction,
    geometry: np.ndarray,
    distance_map: np.ndarray,
    evaluation_config: EvaluationConfig,
    *,
    seeds: Sequence[int] = (BASELINE_SEED,),
    debug: bool,
    visualize: bool,
) -> None:
    if evaluation_config.load_pedestrians_from_geometry:
        pedestrian_count = None
    else:
        free_cell_count = int(np.count_nonzero(geometry == CellType.FREE))
        pedestrian_count = int(
            free_cell_count * evaluation_config.initial_pedestrian_density
        )
    results = []
    for seed in seeds:
        result = run_simulation(
            grid=geometry,
            num_pedestrians=pedestrian_count,
            score_func=score_func,
            seed=seed,
            max_steps=MAX_SIMULATION_STEPS,
        )
        results.append(result)
        if debug:
            _print_debug_paths(f"{label} seed={seed}", result)
        if visualize:
            histories = list(result.trajectories.values())
            exit_positions = {
                tuple(position) for position in np.argwhere(geometry == CellType.EXIT)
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
                distances=distance_map,
                on_step=next_positions,
            )

    if len(results) == 1:
        result = results[0]
        final_metrics = result.metrics[-1]
        print(
            f"{label}: status={result.status}, "
            f"evacuation_time={result.evacuation_time}, "
            f"stranded_count={result.stranded_count}, "
            f"total_waiting_time={final_metrics.total_waiting_time}"
        )
        return

    completed_results = [
        result for result in results if result.evacuation_time is not None
    ]
    evacuation_times = [result.evacuation_time for result in completed_results]
    stranded_counts = [result.stranded_count for result in results]
    total_waiting_times = [
        result.metrics[-1].total_waiting_time for result in results
    ]

    def format_stats(values: Sequence[float | int]) -> str:
        standard_deviation = f"{stdev(values):.2f}" if len(values) > 1 else "n/a"
        return f"mean={fmean(values):.2f}, stddev={standard_deviation}"

    evacuation_time_stats = (
        format_stats(evacuation_times)
        if evacuation_times
        else "mean=n/a, stddev=n/a"
    )
    print(
        f"{label}: completed={len(completed_results)}/{len(results)}, "
        f"evacuation_time_{evacuation_time_stats}"
        f"{' (completed runs only)' if len(completed_results) != len(results) else ''}, "
        f"stranded_count_{format_stats(stranded_counts)}, "
        f"total_waiting_time_{format_stats(total_waiting_times)}"
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run evacuation simulations.")
    parser.add_argument(
        "--scenario",
        choices=("classroom", "emptyroom", "h3"),
        default="classroom",
        help="Geometry used for the simulation.",
    )
    execution_mode = parser.add_mutually_exclusive_group()
    execution_mode.add_argument(
        "--evolve",
        action="store_const",
        const="evolve",
        dest="mode",
        help="Run genetic programming and save its best tree.",
    )
    execution_mode.add_argument(
        "--baselines",
        action="store_const",
        const="baselines",
        dest="mode",
        help="Run both baseline scoring rules.",
    )
    execution_mode.add_argument(
        "--tree",
        type=Path,
        help="Run a simulation using the GP tree saved at this path.",
    )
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
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Evaluate each strategy with this many paired seeds.",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=BASELINE_SEED,
        help="First seed to use (default: 0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.seed_start < 0:
        parser.error("--seed-start must be non-negative")
    seeds = range(args.seed_start, args.seed_start + args.runs)
    if args.debug:
        DEBUG_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        DEBUG_LOG_FILE.write_text("", encoding="utf-8")
    geometry_files = {
        "classroom": CLASSROOM_GEOMETRY_FILE,
        "emptyroom": EMPTYROOM_GEOMETRY_FILE,
        "h3": H3_GEOMETRY_FILE,
    }
    geometry_file = geometry_files[args.scenario]
    geometry = load_geometry_csv(geometry_file)
    evaluation_config = EvaluationConfig(
        geometry_file=geometry_file,
        initial_pedestrian_density=INITIAL_PEDESTRIAN_DENSITY,
        load_pedestrians_from_geometry=False, # load PEDESTRIAN markers from geometry file for all CLI simulation modes.
        # max_simulation_steps=100, #for fast testing, comment before real evole
        # training_seeds=(42,), # for fast testing, comment before real evole
    )
    distance_map = DistanceMap(geometry)
    if args.debug and args.mode != "evolve":
        _print_distance_map(distance_map.distance_map)

    if args.mode == "evolve":
        print(f"Geometry: {args.scenario} ({geometry_file})", flush=True)
        # this is just to add the num_pedestrian information - a counter
        if evaluation_config.load_pedestrians_from_geometry:
            pedestrian_count = int(
                np.count_nonzero(geometry == CellType.PEDESTRIAN)
            )
            print(f"Pedestrians loaded from geometry: {pedestrian_count}", flush=True)
        else:
            pedestrian_count = int(
                np.count_nonzero(geometry == CellType.FREE)
                * evaluation_config.initial_pedestrian_density
            )
            print(f"Pedestrians per simulation: {pedestrian_count}", flush=True)
        if args.debug:
            _print_distance_map(distance_map.distance_map)
        evolution_start = perf_counter()
        population, _ = run_evolution(
            # population_size=100, # for fast testing, comment before real evole
            # generations=5, # for fast testing, comment before real evole
            evaluation_config=evaluation_config,
            show_progress=True,
        )
        best_individual = tools.selBest(population, k=1)[0]
        save_tree(best_individual, DEFAULT_TREE_FILE)
        elapsed_seconds = perf_counter() - evolution_start
        print(f"Scenario: {args.scenario}")
        print(f"Best individual: {best_individual}")
        print(f"Best fitness: {best_individual.fitness.values[0]}")
        print(f"Saved best tree: {DEFAULT_TREE_FILE}")
        print(f"Total evolution time: {elapsed_seconds:.2f} seconds")

        # single run with the evolved GP rule
        _run_and_report(
            "Best GP comparison",
            compile_score_function(best_individual),
            geometry,
            distance_map.distance_map,
            evaluation_config,
            seeds=seeds,
            debug=args.debug,
            visualize=args.visualize,
        )
        return

    if args.tree is not None:
        score_func = compile_score_function(load_tree(args.tree))
        _run_and_report(
            "GP tree",
            score_func,
            geometry,
            distance_map.distance_map,
            evaluation_config,
            seeds=seeds,
            debug=args.debug,
            visualize=args.visualize,
        )
        return

    # No mode also runs baselines until a default GP tree is supplied.
    for label, score_func in (
        (
            "Minimum-distance",
            compile_score_function(create_minimum_distance_tree()),
        ),
        ("Crowd-aware", compile_score_function(create_crowd_aware_tree())),
    ):
        _run_and_report(
            label,
            score_func,
            geometry,
            distance_map.distance_map,
            evaluation_config,
            seeds=seeds,
            debug=args.debug,
            visualize=args.visualize,
        )


if __name__ == "__main__":
    main()