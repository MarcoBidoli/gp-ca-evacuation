from deap import gp

from gp_ca_evacuation.gp.baseline import ScoreFunction
from gp_ca_evacuation.gp.primitives import create_primitive_set


pset = create_primitive_set()


def create_minimum_distance_tree() -> gp.PrimitiveTree:
    return gp.PrimitiveTree.from_string(
        "delta_s",
        pset,
    )


def create_crowd_aware_tree() -> gp.PrimitiveTree:
    return gp.PrimitiveTree.from_string(
        "sub(delta_s, mul(0.5, density_local))",
        pset,
    )


def compile_score_function(tree: gp.PrimitiveTree) -> ScoreFunction:
    return gp.compile(expr=tree, pset=pset)