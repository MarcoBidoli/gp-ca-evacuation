import random
from operator import attrgetter
from statistics import mean, pstdev
from time import perf_counter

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
    show_progress: bool = False,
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

    def record_generation(
        generation: int,
        nevals: int,
        current_population: list[gp.PrimitiveTree],
        generation_start: float,
    ) -> None:
        generation_statistics = statistics.compile(current_population)
        logbook.record(
            gen=generation,
            nevals=nevals,
            **generation_statistics,
        )
        if show_progress:
            elapsed_seconds = perf_counter() - generation_start
            print(
                f"Generation {generation}/{generations}: "
                f"population={population_size}, evaluated={nevals}, "
                f"best fitness={generation_statistics['min']:.3f}, "
                f"average={generation_statistics['avg']:.3f}, "
                f"std={generation_statistics['std']:.3f}, "
                f"time={elapsed_seconds:.2f}s",
                flush=True,
            )

    generation_start = perf_counter()
    nevals = evaluate_invalid(population)
    record_generation(0, nevals, population, generation_start)

    for generation in range(1, generations + 1):
        generation_start = perf_counter()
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
        record_generation(generation, nevals, population, generation_start)

    return population, logbook
