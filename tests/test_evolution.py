import pytest
from deap import base, gp

from gp_ca_evacuation.gp import evolution
from gp_ca_evacuation.gp.evaluation import EvaluationConfig


def test_create_toolbox():
    assert isinstance(evolution.create_toolbox(), base.Toolbox)


def test_generate_individual():
    individual = evolution.create_toolbox().individual()

    assert isinstance(individual, gp.PrimitiveTree)
    assert individual.fitness.weights == (-1.0,)
    individual.fitness.values = (1.0,)
    assert individual.fitness.valid


def test_generate_population():
    population = evolution.create_toolbox().population(n=5)

    assert len(population) == 5
    assert all(isinstance(individual, gp.PrimitiveTree) for individual in population)


def test_registered_evaluator(monkeypatch: pytest.MonkeyPatch):
    evaluated = []
    config = EvaluationConfig(training_seeds=(17,))

    def fake_evaluate(individual, config):
        evaluated.append((individual, config))
        return (12.5,)

    monkeypatch.setattr(evolution.evaluation, "evaluate_individual", fake_evaluate)
    toolbox = evolution.create_toolbox(evaluation_config=config)
    individual = toolbox.individual()

    assert toolbox.evaluate(individual) == (12.5,)
    default_toolbox = evolution.create_toolbox()
    default_individual = default_toolbox.individual()

    assert default_toolbox.evaluate(default_individual) == (12.5,)
    assert evaluated == [
        (individual, config),
        (
            default_individual,
            evolution.evaluation.DEFAULT_EVALUATION_CONFIG,
        ),
    ]


def test_run_evolution_passes_evaluation_config(
    monkeypatch: pytest.MonkeyPatch,
):
    config = EvaluationConfig(training_seeds=(17,))
    received_configs = []

    def fake_evaluate(individual, config):
        received_configs.append(config)
        return (float(len(individual)),)

    monkeypatch.setattr(evolution.evaluation, "evaluate_individual", fake_evaluate)
    evolution.run_evolution(
        population_size=2,
        generations=0,
        elite_count=0,
        evaluation_config=config,
    )

    assert received_configs == [config, config]


def test_variation_respects_max_tree_height(monkeypatch: pytest.MonkeyPatch):
    toolbox = evolution.create_toolbox()
    pset = evolution.evaluation.pset
    deep_tree = (
        "add(add(add(add(add(add(delta_s, delta_s), delta_s), "
        "delta_s), delta_s), delta_s), delta_s)"
    )
    first = toolbox.individual()
    second = toolbox.individual()
    first[0 : len(first)] = gp.PrimitiveTree.from_string(deep_tree, pset)
    second[0 : len(second)] = gp.PrimitiveTree.from_string(deep_tree, pset)

    choices = iter((float, 2, 1))

    def choose(sequence):
        try:
            return next(choices)
        except StopIteration:
            return sequence[0]

    monkeypatch.setattr(gp.random, "choice", choose)
    crossed = toolbox.mate(first, second)
    assert first.height > 6
    assert all(individual.height <= 6 for individual in crossed)

    mutation_parent = toolbox.individual()
    mutation_parent[0 : len(mutation_parent)] = gp.PrimitiveTree.from_string(
        deep_tree,
        pset,
    )
    original = str(mutation_parent)
    with monkeypatch.context() as mutation_random:
        mutation_random.setattr(gp.random, "randrange", lambda *_: 6)
        mutation_random.setattr(gp.random, "randint", lambda *_: 2)
        mutated = toolbox.mutate(mutation_parent)[0]

    assert mutation_parent.height > 6
    assert mutated.height <= 6
    assert str(mutated) == original


def _run_small_evolution(
    monkeypatch: pytest.MonkeyPatch,
    seed: int | None = None,
):
    monkeypatch.setattr(
        evolution.evaluation,
        "evaluate_individual",
        lambda individual, config: (float(len(individual)),),
    )
    return evolution.run_evolution(population_size=10, generations=3, seed=seed)


def test_evolution_completes(monkeypatch: pytest.MonkeyPatch):
    _, logbook = _run_small_evolution(monkeypatch)

    assert logbook.select("gen") == [0, 1, 2, 3]


def test_random_seed_reproducibility(monkeypatch: pytest.MonkeyPatch):
    population, logbook = _run_small_evolution(monkeypatch, seed=123)
    repeated_population, repeated_logbook = _run_small_evolution(
        monkeypatch,
        seed=123,
    )

    assert [str(individual) for individual in population] == [
        str(individual) for individual in repeated_population
    ]
    assert list(logbook) == list(repeated_logbook)


def test_final_population_size_is_preserved(monkeypatch: pytest.MonkeyPatch):
    population, _ = _run_small_evolution(monkeypatch)

    assert len(population) == 10


def test_final_population_has_valid_fitness(monkeypatch: pytest.MonkeyPatch):
    population, _ = _run_small_evolution(monkeypatch)

    assert all(individual.fitness.valid for individual in population)


def test_logbook_records_required_fields(monkeypatch: pytest.MonkeyPatch):
    _, logbook = _run_small_evolution(monkeypatch)
    required_fields = {"gen", "nevals", "avg", "std", "min", "max"}

    assert all(required_fields <= record.keys() for record in logbook)


def test_elitism_keeps_best_fitness_from_worsening(
    monkeypatch: pytest.MonkeyPatch,
):
    _, logbook = _run_small_evolution(monkeypatch)
    best_fitness = logbook.select("min")

    assert all(
        current <= previous
        for previous, current in zip(best_fitness, best_fitness[1:])
    )
