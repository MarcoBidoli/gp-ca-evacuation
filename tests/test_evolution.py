import pytest
from deap import base, gp

from gp_ca_evacuation.gp import evolution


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

    def fake_evaluate(individual):
        evaluated.append(individual)
        return (12.5,)

    monkeypatch.setattr(evolution.evaluation, "evaluate_individual", fake_evaluate)
    toolbox = evolution.create_toolbox()
    individual = toolbox.individual()

    assert toolbox.evaluate(individual) == (12.5,)
    assert evaluated == [individual]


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
