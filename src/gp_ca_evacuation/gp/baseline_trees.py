from pathlib import Path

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


def save_tree(tree: gp.PrimitiveTree, path: str | Path) -> None:
    tree_path = Path(path)
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    tree_path.write_text(f"{tree}\n", encoding="utf-8")


def load_tree(path: str | Path) -> gp.PrimitiveTree:
    tree_path = Path(path)
    if not tree_path.is_file():
        raise FileNotFoundError(f"GP tree file not found: {tree_path}")
    expression = tree_path.read_text(encoding="utf-8").strip()
    return gp.PrimitiveTree.from_string(expression, pset)
