from gp_ca_evacuation.ca_simulation.pedestrian import Pedestrian
from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.distance_field import DistanceMap

Position = tuple[int, int]


def _density_around(
    center: Position,
    active_positions: set[Position],
    rows: int,
    cols: int,
) -> float:
    row, col = center
    neighbors = [
        (row + row_offset, col + col_offset)
        for row_offset in (-1, 0, 1)
        for col_offset in (-1, 0, 1)
        if (row_offset, col_offset) != (0, 0)
        and 0 <= row + row_offset < rows
        and 0 <= col + col_offset < cols
    ]
    if not neighbors:
        return 0.0
    occupied_count = sum(position in active_positions for position in neighbors)
    return occupied_count / len(neighbors)


def extract_features(
    pedestrian: Pedestrian,
    candidate: Position,
    active_positions: set[Position],
    exit_positions: list[Position],
    distance_map: DistanceMap,
) -> tuple[float, float, float, float]:
    """Return geodesic progress, local/exit density, and cumulative wait time."""
    candidate_row, candidate_col = candidate

    # consider that this is squared distance from exits, not geodesic distance if any problem will occur later
    nearest_exit = min(
        exit_positions,
        key=lambda exit_position: (
            (exit_position[0] - candidate_row) ** 2
            + (exit_position[1] - candidate_col) ** 2
        ),
    )
    density_local = _density_around(
        candidate,
        active_positions,
        distance_map.rows,
        distance_map.cols,
    )
    density_exit = _density_around(
        nearest_exit,
        active_positions,
        distance_map.rows,
        distance_map.cols,
    )
    current_distance = distance_map.get_distance(pedestrian.position)
    candidate_distance = distance_map.get_distance(candidate)
    delta_s = (
        0.0
        if current_distance == candidate_distance
        else current_distance - candidate_distance
    )
    return (
        delta_s,
        density_local,
        density_exit,
        float(pedestrian.cumulative_waiting_time),
    )
