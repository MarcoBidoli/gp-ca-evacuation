from operator import attrgetter

from deap import base, creator, gp, tools

from gp_ca_evacuation.gp import evaluation

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))

if not hasattr(creator, "Individual"):
    creator.create(
        "Individual",
        gp.PrimitiveTree,
        fitness=creator.FitnessMin, # type: ignore
    )


def create_toolbox() -> base.Toolbox:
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
    toolbox.register("evaluate", evaluation.evaluate_individual)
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
