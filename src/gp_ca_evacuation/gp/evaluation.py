from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from deap import gp

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.experiments.recorder import SimulationResult
from gp_ca_evacuation.experiments.runner import run_simulation
from gp_ca_evacuation.geometry_io import load_geometry_csv
from gp_ca_evacuation.gp.baseline import ScoreFunction
from gp_ca_evacuation.gp.primitives import create_primitive_set

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLASSROOM_GEOMETRY_FILE = (
    PROJECT_ROOT / "data" / "classroom" / "classroom_geometry.csv"
)
TRAINING_SEEDS = (42, 123, 456, 789, 1024)
INITIAL_PEDESTRIAN_DENSITY = 0.05
MAX_SIMULATION_STEPS = 1000

# Fixed weights from baseline runs
LAMBDA_S = 5.0
W_B = 16 / 3

pset = create_primitive_set()


@dataclass(frozen=True)
class FitnessComponents:
    evacuation_time: float
    stranded_count: float
    blocked_ratio_sum: float


@dataclass(frozen=True)
class EvaluationDiagnostics:
    tree_signature: str # evaluated GP tree
    per_seed_components: dict[int, FitnessComponents] # results for each individual seed
    mean_components: FitnessComponents # avg results across seeds
    mean_fitness: float # final average fitness


def _components_from_result(result: SimulationResult) -> FitnessComponents:
    """Converts a simulation result into the three fitness components"""
    evacuation_time = (
        result.evacuation_time
        if result.evacuation_time is not None
        else MAX_SIMULATION_STEPS
    )
    return FitnessComponents(
        evacuation_time=float(evacuation_time),
        stranded_count=float(result.stranded_count),
        blocked_ratio_sum=sum(metric.blocked_ratio for metric in result.metrics),
    )

# fitness - lower is better
def calculate_run_cost(components: FitnessComponents) -> float:
    """Calculates the fitness for one simulation run"""
    return (
        components.evacuation_time
        + LAMBDA_S * components.stranded_count
        + W_B * components.blocked_ratio_sum
    )

@lru_cache(maxsize=1)
def _load_training_grid():
    return load_geometry_csv(CLASSROOM_GEOMETRY_FILE)


def evaluate_individual(individual: gp.PrimitiveTree) -> tuple[float]:
    score_func: ScoreFunction = gp.compile(expr=individual, pset=pset)
    grid = _load_training_grid()
    num_pedestrians = int(
        np.count_nonzero(grid == CellType.FREE) * INITIAL_PEDESTRIAN_DENSITY
    )
    results = [
        run_simulation(
            grid=grid,
            num_pedestrians=num_pedestrians,
            score_func=score_func,
            seed=seed,
            max_steps=MAX_SIMULATION_STEPS,
        )
        for seed in TRAINING_SEEDS
    ]

    per_seed_components = {
        result.seed: _components_from_result(result) for result in results
    }
    mean_components = FitnessComponents(
        evacuation_time=mean(
            components.evacuation_time
            for components in per_seed_components.values()
        ),
        stranded_count=mean(
            components.stranded_count
            for components in per_seed_components.values()
        ),
        blocked_ratio_sum=mean(
            components.blocked_ratio_sum
            for components in per_seed_components.values()
        ),
    )
    mean_fitness = mean(
        calculate_run_cost(components)
        for components in per_seed_components.values()
    )
    setattr(
        individual,
        "evaluation_diagnostics",
        EvaluationDiagnostics(
            tree_signature=str(individual),
            per_seed_components=per_seed_components,
            mean_components=mean_components,
            mean_fitness=mean_fitness,
        ),
    )
    return (mean_fitness,)


def get_evaluation_diagnostics(
    individual: gp.PrimitiveTree,
) -> EvaluationDiagnostics | None:
    """Retrieves the diagnostics previously attached to an individual"""
    diagnostics = getattr(individual, "evaluation_diagnostics", None)
    if diagnostics is None or diagnostics.tree_signature != str(individual):
        return None
    return diagnostics
