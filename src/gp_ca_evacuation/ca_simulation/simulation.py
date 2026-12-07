from collections.abc import Collection

import numpy as np
from numpy.typing import ArrayLike

from gp_ca_evacuation.ca_simulation.pedestrian import Pedestrian
from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap


class CAFloorSimulation:
    def __init__(
        self,
        grid: ArrayLike,
        map_lambda_factor: float = 1.5,
        map_wall_value: float = 500.0,
        load_existing_pedestrians: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.geometry_grid = grid
        self.floor_map = DistanceMap(
            grid=grid,
            lambda_factor=map_lambda_factor,
            wall_value=map_wall_value,
        )
        self.rng = rng if rng is not None else np.random.default_rng()
        self.pedestrians: list[Pedestrian] = []
        if load_existing_pedestrians:
            self.load_pedestrians_from_grid()

    def place_pedestrians(
        self,
        num_pedestrians: int,
        cell_types: Collection[CellType] = (CellType.FREE,),
    ) -> None:
        if num_pedestrians <= 0:
            raise ValueError(
                f"num_pedestrians must be non-negative, got {num_pedestrians}"
            )
        if num_pedestrians == 0: # nothing to do
            return

        candidate_positions = self.floor_map.get_coordinates_for_cell_types(cell_types)
        existing_map_pedestrians = set(
            self.floor_map.get_coordinates_for_cell_types((CellType.PEDESTRIAN,))
        )
        occupied_positions = {pedestrian.position for pedestrian in self.pedestrians}
        available_positions = [
            position
            for position in candidate_positions
            if position not in existing_map_pedestrians
            and position not in occupied_positions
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