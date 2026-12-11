import numpy as np
import pytest
from deap import gp

from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.experiments.recorder import (
    SimulationMetrics,
    SimulationResult,
)
from gp_ca_evacuation.gp import evaluation
from gp_ca_evacuation.gp.baseline import ScoreFunction
from gp_ca_evacuation.gp.evaluation import (
    DEFAULT_EVALUATION_CONFIG,
    EvaluationConfig,
    FitnessComponents,
    calculate_run_cost,
    get_evaluation_diagnostics,
)
from gp_ca_evacuation.gp.primitives import create_primitive_set


def _result(
    seed: int,
    evacuation_time: int | None,
    stranded_count: int,
    blocked_ratios: list[float],
) -> SimulationResult:
    metrics = [
        SimulationMetrics(
            step=step,
            evacuated_count=0,
            remaining_count=stranded_count,
            evacuation_percentage=0.0,
            blocked_ratio=blocked_ratio,
            average_waiting_time=0.0,
            total_waiting_time=0,
            average_distance_to_exit=0.0,
        )
        for step, blocked_ratio in enumerate(blocked_ratios)
    ]
    return SimulationResult(
        seed=seed,
        metrics=metrics,
        trajectories={},
        status="completed" if stranded_count == 0 else "step_limit_reached",
        evacuation_time=evacuation_time,
        stranded_count=stranded_count,
    )


def test_calculate_run_cost_combines_all_fitness_components():
    components = FitnessComponents(
        evacuation_time=10.0,
        stranded_count=2.0,
        blocked_ratio_sum=1.5,
    )
    config = EvaluationConfig(lambda_s=2.0, w_b=3.0)

    assert calculate_run_cost(components, config) == pytest.approx(18.5)


def test_default_evaluation_config_matches_previous_defaults():
    assert DEFAULT_EVALUATION_CONFIG == EvaluationConfig(
        geometry_file=(
            evaluation.PROJECT_ROOT
            / "data"
            / "classroom"
            / "classroom_geometry.csv"
        ),
        training_seeds=(42, 123, 456, 789, 1024),
        initial_pedestrian_density=0.05,
        max_simulation_steps=1000,
        lambda_s=5.0,
        w_b=16 / 3,
    )


def test_evaluate_individual_returns_mean_tuple_and_stores_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
):
    training_grid = np.array(
        [[CellType.EXIT, CellType.FREE, CellType.FREE, CellType.FREE]]
    )
    seeds = (42, 123)
    calls: list[tuple[int, int, int]] = []
    config = EvaluationConfig(
        geometry_file=evaluation.PROJECT_ROOT / "custom_geometry.csv",
        training_seeds=seeds,
        initial_pedestrian_density=0.5,
        max_simulation_steps=10,
    )

    def fake_run_simulation(
        grid: np.ndarray,
        num_pedestrians: int | None,
        score_func: ScoreFunction,
        seed: int,
        max_steps: int = 500,
    ) -> SimulationResult:
        np.testing.assert_array_equal(grid, training_grid)
        assert score_func(1.0, 0.0, 0.0, 0.0) == 1.0
        calls.append((seed, num_pedestrians or 0, max_steps))
        if seed == 42:
            return _result(
                seed,
                evacuation_time=None,
                stranded_count=1,
                blocked_ratios=[0] + [1 / 8] * 8,
            )
        return _result(
            seed,
            evacuation_time=5,
            stranded_count=0,
            blocked_ratios=[0, 1, 1],
        )

    def fake_load_geometry(geometry_file):
        assert geometry_file == config.geometry_file
        return training_grid

    monkeypatch.setattr(evaluation, "load_geometry_csv", fake_load_geometry)
    monkeypatch.setattr(evaluation, "run_simulation", fake_run_simulation)

    pset = create_primitive_set()
    individual = gp.PrimitiveTree.from_string("delta_s", pset)

    evaluation._load_training_grid.cache_clear()
    fitness = evaluation.evaluate_individual(individual, config)

    assert fitness == pytest.approx((18.0,))
    assert calls == [(42, 1, 10), (123, 1, 10)]
    diagnostics = get_evaluation_diagnostics(individual)
    assert diagnostics is not None
    assert diagnostics.tree_signature == str(individual)
    assert diagnostics.per_seed_components == {
        42: FitnessComponents(10.0, 1.0, 1.0),
        123: FitnessComponents(5.0, 0.0, 2.0),
    }
    assert diagnostics.mean_components == FitnessComponents(7.5, 0.5, 1.5)
    assert diagnostics.mean_fitness == pytest.approx(18.0)

    individual[0 : len(individual)] = gp.PrimitiveTree.from_string(
        "sub(delta_s, delta_s)",
        pset,
    )

    assert get_evaluation_diagnostics(individual) is None


def test_training_grid_cache_uses_geometry_path(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
):
    first_path = evaluation.PROJECT_ROOT / "first_geometry.csv"
    second_path = evaluation.PROJECT_ROOT / "second_geometry.csv"
    first_grid = np.array([[CellType.EXIT]])
    second_grid = np.array([[CellType.FREE]])
    loaded_paths = []

    def fake_load_geometry(geometry_file):
        loaded_paths.append(geometry_file)
        return first_grid if geometry_file == first_path else second_grid

    monkeypatch.setattr(evaluation, "load_geometry_csv", fake_load_geometry)
    evaluation._load_training_grid.cache_clear()
    request.addfinalizer(evaluation._load_training_grid.cache_clear)

    np.testing.assert_array_equal(
        evaluation._load_training_grid(first_path),
        first_grid,
    )
    np.testing.assert_array_equal(
        evaluation._load_training_grid(second_path),
        second_grid,
    )
    assert loaded_paths == [first_path, second_path]
