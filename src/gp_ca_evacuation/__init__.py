from pathlib import Path

from gp_ca_evacuation.ca_simulation.simulation import CAFloorSimulation
from gp_ca_evacuation.cell_types import CellType
from gp_ca_evacuation.geometry_io import load_geometry_csv
from gp_ca_evacuation.visualization import visualize_room

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPTYROOM_GEOMETRY_FILE = (
    PROJECT_ROOT / "data" / "emptyroom" / "emptyroom_geometry.csv"
)
INITIAL_PEDESTRIAN_DENSITY = 0.05


def main() -> None:
    geometry = load_geometry_csv(EMPTYROOM_GEOMETRY_FILE)
    emptyroom_simulation = CAFloorSimulation(geometry)
    free_cell_count = len(
        emptyroom_simulation.floor_map.get_coordinates_for_cell_types((CellType.FREE,))
    )
    pedestrian_count = int(free_cell_count * INITIAL_PEDESTRIAN_DENSITY)
    emptyroom_simulation.place_pedestrians(pedestrian_count)
    visualize_room(emptyroom_simulation.geometry_grid, emptyroom_simulation.pedestrians)

if __name__ == "__main__":
    main()