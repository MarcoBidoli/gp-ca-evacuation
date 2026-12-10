from collections.abc import Collection

import numpy as np
from numpy.typing import ArrayLike

from gp_ca_evacuation.ca_simulation.pedestrian import Pedestrian
from gp_ca_evacuation.ca_simulation.features import (
    Position,
    extract_features,
)
from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap
from gp_ca_evacuation.gp.baseline import ScoreFunction, minimum_distance_score

_OVERTAKING_PROBABILITY = 0.70
_SLOWDOWN_PROBABILITY = 0.05


def _select_best_target(
    candidates: list[Position],
    pedestrian: Pedestrian,
    active_positions: set[Position],
    exit_positions: list[Position],
    distance_map: DistanceMap,
    score_func: ScoreFunction,
) -> Position | None:
    best_target = None
    best_score = float("-inf")
    for candidate in candidates:
        features = extract_features(
            pedestrian=pedestrian,
            candidate=candidate,
            active_positions=active_positions,
            exit_positions=exit_positions,
            distance_map=distance_map,
        )
        score = score_func(*features)
        if score > best_score:
            best_score = score
            best_target = candidate
    return best_target


class CAFloorSimulation:
    def __init__(
        self,
        grid: ArrayLike,
        map_lambda_factor: float = 1.5,
        map_wall_value: float = 500.0,
        load_existing_pedestrians: bool = False,
        rng: np.random.Generator | None = None,
        score_func: ScoreFunction = minimum_distance_score,
    ) -> None:
        self.geometry_grid = np.array(grid, copy=True)
        self.floor_map = DistanceMap(
            grid=self.geometry_grid,
            lambda_factor=map_lambda_factor,
            wall_value=map_wall_value,
        )
        self.exit_positions = self.floor_map.get_coordinates_for_cell_types(
            (CellType.EXIT,)
        )
        self.rng = rng if rng is not None else np.random.default_rng()
        self.score_func = score_func
        self.pedestrians: list[Pedestrian] = []
        self.last_blocked_ratio = 0.0
        if load_existing_pedestrians:
            self.load_pedestrians_from_grid()

    def place_pedestrians(
        self,
        num_pedestrians: int,
        cell_types: Collection[CellType] = (CellType.FREE,),
    ) -> None:
        if num_pedestrians < 0:
            raise ValueError(
                f"num_pedestrians must be non-negative, got {num_pedestrians}"
            )
        self.floor_map.grid[
            self.floor_map.grid == CellType.PEDESTRIAN.value
        ] = CellType.FREE.value
        if num_pedestrians == 0: # nothing to do
            return

        candidate_positions = self.floor_map.get_coordinates_for_cell_types(cell_types)
        occupied_positions = {pedestrian.position for pedestrian in self.pedestrians}
        available_positions = [
            position
            for position in candidate_positions
            if position not in occupied_positions
        ]
        if num_pedestrians > len(available_positions):
            raise ValueError(
                f"Cannot place {num_pedestrians} pedestrians in "
                f"{len(available_positions)} eligible cells"
            )

        selected_indices = self.rng.choice(
            len(available_positions),
            size=num_pedestrians,
            replace=False,
        )
        next_id = max(
            (pedestrian.id for pedestrian in self.pedestrians),
            default=-1,
        ) + 1
        new_pedestrians = [
            Pedestrian(
                id=next_id + offset,
                position=available_positions[int(index)],
            )
            for offset, index in enumerate(selected_indices)
        ]
        self.pedestrians.extend(new_pedestrians)

    def load_pedestrians_from_grid(self) -> None:
        existing_positions = {pedestrian.position for pedestrian in self.pedestrians}
        pedestrian_positions = self.floor_map.get_coordinates_for_cell_types(
            (CellType.PEDESTRIAN,)
        )
        new_positions = [
            position
            for position in pedestrian_positions
            if position not in existing_positions
        ]
        next_id = max(
            (pedestrian.id for pedestrian in self.pedestrians),
            default=-1,
        ) + 1
        self.pedestrians.extend(
            Pedestrian(id=next_id + offset, position=position)
            for offset, position in enumerate(new_positions)
        )
        for position in pedestrian_positions:
            self.floor_map.grid[position] = CellType.FREE.value

    def step(self) -> None:
        # setting pedestrians on an exit cell as evacuated
        for pedestrian in self.pedestrians:
            if not pedestrian.evacuated and self.floor_map.get_cell_type(
                pedestrian.position
            ) == CellType.EXIT:
                pedestrian.evacuated = True

        active_pedestrians_indices = [
            index
            for index, pedestrian in enumerate(self.pedestrians)
            if not pedestrian.evacuated
        ]
        starting_positions = {
            index: self.pedestrians[index].position
            for index in active_pedestrians_indices
        }
        occupied_positions = {
            self.pedestrians[index].position: index for index in active_pedestrians_indices
        }
        active_positions = set(occupied_positions)
        proposals: dict[int, Position] = {}

        # computing for each active pedestrian the target position of this step
        for index in active_pedestrians_indices:
            pedestrian = self.pedestrians[index]
            row, col = pedestrian.position
            neighbors = [
                (row + row_offset, col + col_offset)
                for row_offset in (-1, 0, 1)
                for col_offset in (-1, 0, 1)
                if (row_offset, col_offset) != (0, 0) # skip current position
                and 0 <= row + row_offset < self.floor_map.rows
                and 0 <= col + col_offset < self.floor_map.cols
            ]
            valid_targets = [
                position
                for position in neighbors
                if self.floor_map.get_cell_type(position) != CellType.WALL
                and (
                    position in occupied_positions
                    or self.floor_map.get_cell_type(position)
                    in (CellType.FREE, CellType.OBSTACLE, CellType.EXIT)
                )
            ]
            target = _select_best_target(
                valid_targets,
                pedestrian=pedestrian,
                active_positions=active_positions,
                exit_positions=self.exit_positions,
                distance_map=self.floor_map,
                score_func=self.score_func,
            )
            if target is not None:
                if self.rng.random() < _SLOWDOWN_PROBABILITY:
                    continue
                if (
                    self.floor_map.get_cell_type(target) == CellType.OBSTACLE
                    and self.rng.random() >= _OVERTAKING_PROBABILITY
                ):
                    continue
                proposals[index] = target

        # random conflicts resolution
        contenders_by_target: dict[Position, list[int]] = {}
        for index, target in proposals.items():
            contenders_by_target.setdefault(target, []).append(index)
        selected_moves: dict[int, Position] = {}
        for target, contenders in contenders_by_target.items():
            winner = (
                int(self.rng.choice(contenders))
                if len(contenders) > 1
                else contenders[0]
            )
            selected_moves[winner] = target

        # prunes moves that target a cell currently occupied by a pedestrian who is not moving
        while True:
            blocked_indices = [
                index
                for index, target in selected_moves.items()
                if target in occupied_positions
                and occupied_positions[target] not in selected_moves
            ]
            if not blocked_indices:
                break
            for index in blocked_indices:
                del selected_moves[index]

        active_count = len(active_pedestrians_indices)
        self.last_blocked_ratio = (
            (active_count - len(selected_moves)) / active_count
            if active_count
            else 0.0
        )

        # final position update
        for index, target in selected_moves.items():
            pedestrian = self.pedestrians[index]
            pedestrian.position = target
            if self.floor_map.get_cell_type(target) == CellType.EXIT:
                pedestrian.evacuated = True

        # update waiting time foreach active pedestrian
        for index in active_pedestrians_indices:
            pedestrian = self.pedestrians[index]
            if pedestrian.position == starting_positions[index]:
                pedestrian.cumulative_waiting_time += 1

        # recording pedestrian path to compute stats later
        for pedestrian in self.pedestrians:
            pedestrian.record_position()
