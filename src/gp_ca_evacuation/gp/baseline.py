from typing import Protocol


class ScoreFunction(Protocol):
    def __call__(
        self,
        delta_s: float,
        density_local: float,
        density_exit: float,
        t_wait: float,
    ) -> float: ...


def minimum_distance_score(
    delta_s: float,
    density_local: float,
    density_exit: float,
    t_wait: float,
) -> float:
    return delta_s


def crowd_aware_score(
    delta_s: float,
    density_local: float,
    density_exit: float,
    t_wait: float,
) -> float:
    return delta_s - 0.5 * density_local
