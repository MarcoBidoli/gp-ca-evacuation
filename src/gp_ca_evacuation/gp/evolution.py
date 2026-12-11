import random
from operator import attrgetter
from statistics import mean, pstdev

from deap import algorithms, base, creator, gp, tools

from gp_ca_evacuation.gp import evaluation

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))

if not hasattr(creator, "Individual"):
    creator.create(
        "Individual",
        gp.PrimitiveTree,
        fitness=creator.FitnessMin, # type: ignore
    )


def create_toolbox(
    evaluation_config: evaluation.EvaluationConfig = (
        evaluation.DEFAULT_EVALUATION_CONFIG
    ),
) -> base.Toolbox:
    toolbox = base.Toolbox()
    pset = evaluation.pset
    max_tree_height = 6

    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=2)
    toolbox.register(
        "individual",
        tools.initIterate,
        creator.Individual, # type: ignore
        toolbox.expr, # type: ignore
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual) # type: ignore
    toolbox.register(
        "evaluate",
        evaluation.evaluate_individual,
        config=evaluation_config,
    )
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, pset=pset, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset) # type: ignore

    toolbox.decorate(
        "mate",
        gp.staticLimit(key=attrgetter("height"), max_value=max_tree_height),
    )
    toolbox.decorate(
        "mutate",
        gp.staticLimit(key=attrgetter("height"), max_value=max_tree_height),
    )

    return toolbox


def run_evolution(
    population_size: int = 100,
    generations: int = 50,
    crossover_probability: float = 0.8,
    mutation_probability: float = 0.15,
    elite_count: int = 2,
    seed: int | None = None,
    evaluation_config: evaluation.EvaluationConfig = (
        evaluation.DEFAULT_EVALUATION_CONFIG
    ),
) -> tuple[list[gp.PrimitiveTree], tools.Logbook]:

    # params check (you-never-know)
    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    if not 0 <= elite_count < population_size:
        raise ValueError("elite_count must be between 0 and population_size - 1")
    if generations < 0:
        raise ValueError("generations cannot be negative")
    if not 0 <= crossover_probability <= 1:
        raise ValueError("Invalid crossover probability")
    if not 0 <= mutation_probability <= 1:
        raise ValueError("Invalid mutation probability")

    if seed is not None:
        random.seed(seed)

    toolbox = create_toolbox(evaluation_config=evaluation_config)
    population = toolbox.population(n=population_size)  # type: ignore

    # helper to evaluate only newly changed offspring (fitness was invalidated)
    def evaluate_invalid(individuals: list[gp.PrimitiveTree]) -> int:
        invalid_individuals = [
            individual for individual in individuals if not individual.fitness.valid # type: ignore
        ]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_individuals)  # type: ignore
        for individual, fitness in zip(invalid_individuals, fitnesses, strict=True):
            individual.fitness.values = fitness # type: ignore
        return len(invalid_individuals)

    statistics = tools.Statistics(
        lambda individual: individual.fitness.values[0], # remember fitness in DEAP is (value,)
    )
    statistics.register("avg", mean)
    statistics.register("std", pstdev)
    statistics.register("min", min)
    statistics.register("max", max)

    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals", "avg", "std", "min", "max"] # type: ignore
    nevals = evaluate_invalid(population)
    # Unpack statistics dict into arguments (avg, std, min, max)
    logbook.record(gen=0, nevals=nevals, **statistics.compile(population))

    for generation in range(1, generations + 1):
        elites = [
            toolbox.clone(individual) # type: ignore
            for individual in tools.selBest(population, k=elite_count)
        ]
        # tournament selection
        parents = toolbox.select(population, k=population_size - elite_count)  # type: ignore

        # varAnd applies xo and mut in a single step
        offspring = algorithms.varAnd(
            parents, # cloned
            toolbox,
            crossover_probability, # calls .mate(p1, p2) if xo prob occurs
            mutation_probability, # calls .mutate(ind) if prob occurs
        )
        nevals = evaluate_invalid(offspring)
        population = elites + offspring
        logbook.record(
            gen=generation,
            nevals=nevals,
            **statistics.compile(population),
        )

    return population, logbook
