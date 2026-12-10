from dataclasses import dataclass
from typing import Literal

from gp_ca_evacuation.ca_simulation.features import Position
from gp_ca_evacuation.ca_simulation.simulation import CAFloorSimulation

SimulationStatus = Literal["completed", "step_limit_reached"]


@dataclass(frozen=True)
class SimulationMetrics:
    step: int
    evacuated_count: int
    remaining_count: int
    evacuation_percentage: float
    blocked_ratio: float
    average_waiting_time: float
    total_waiting_time: int
    average_distance_to_exit: float


@dataclass(frozen=True)
class SimulationResult:
    seed: int
    metrics: list[SimulationMetrics]
    trajectories: dict[int, list[Position]]
    status: SimulationStatus
    evacuation_time: int | None
    stranded_count: int


class SimulationRecorder:
    def __init__(self, simulation: CAFloorSimulation) -> None:
        self.simulation = simulation
        self.metrics: list[SimulationMetrics] = []
        self.trajectories = {
            pedestrian.id: [] for pedestrian in simulation.pedestrians
        }

    def record(self, step: int) -> None:
        pedestrians = self.simulation.pedestrians
        active_pedestrians = [
            pedestrian for pedestrian in pedestrians if not pedestrian.evacuated
        ]
        evacuated_count = len(pedestrians) - len(active_pedestrians)
        total_count = len(pedestrians)
        average_waiting_time = (
            sum(
                pedestrian.cumulative_waiting_time
                for pedestrian in active_pedestrians
            )
            / len(active_pedestrians)
            if active_pedestrians
            else 0.0
        )
        average_distance_to_exit = (
            sum(
                self.simulation.floor_map.get_distance(pedestrian.position)
                for pedestrian in active_pedestrians
            )
            / len(active_pedestrians)
            if active_pedestrians
            else 0.0
        )

        self.metrics.append(
            SimulationMetrics(
                step=step,
                evacuated_count=evacuated_count,
                remaining_count=len(active_pedestrians),
                evacuation_percentage=(
                    100.0 * evacuated_count / total_count if total_count else 100.0
                ),
                blocked_ratio=self.simulation.last_blocked_ratio,
                average_waiting_time=average_waiting_time,
                total_waiting_time=sum(
                    pedestrian.cumulative_waiting_time for pedestrian in pedestrians
                ),
                average_distance_to_exit=average_distance_to_exit,
            )
        )
        for pedestrian in pedestrians:
            self.trajectories[pedestrian.id].append(pedestrian.position)

    def get_results(self, seed: int) -> SimulationResult:
        stranded_count = sum(
            not pedestrian.evacuated for pedestrian in self.simulation.pedestrians
        )
        status: SimulationStatus = (
            "completed" if stranded_count == 0 else "step_limit_reached"
        )
        evacuation_time = (
            self.metrics[-1].step if status == "completed" else None
        )
        return SimulationResult(
            seed=seed,
            metrics=self.metrics.copy(),
            trajectories={
                pedestrian_id: trajectory.copy()
                for pedestrian_id, trajectory in self.trajectories.items()
            },
            status=status,
            evacuation_time=evacuation_time,
            stranded_count=stranded_count,
        )
