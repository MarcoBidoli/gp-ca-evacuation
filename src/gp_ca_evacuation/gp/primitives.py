import operator
from deap import gp


def protected_div(a, b):
    return a / b if abs(b) > 1e-5 else 1.0


def create_primitive_set():
    pset = gp.PrimitiveSet("MAIN", arity=4)

    pset.renameArguments(
        ARG0="delta_s",
        ARG1="density_local",
        ARG2="density_exit",
        ARG3="t_wait",
    )

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(protected_div, 2)

    return pset