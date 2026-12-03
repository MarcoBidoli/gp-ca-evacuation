from pathlib import Path
import numpy as np
import argparse

from optimization4ai_h3_evacuation.distance_field import DistanceMap

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_FILE = PROJECT_ROOT / "data" / "h3_geometry.csv"

parser = argparse.ArgumentParser(
    description="Choose the file to compute the Distances Map"
)

parser.add_argument(
    "--file",
    type=Path,
    default=Path(DEFAULT_FILE),
    help="Choose the file to compute the Distances Map"
)

args = parser.parse_args()

def save_distance_map_csv(distance_map: np.ndarray, csv_path: str | Path, fmt: str = "%.2f") -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, distance_map, delimiter=",", fmt=fmt)

if __name__ == "__main__":
    geometry_plan = np.loadtxt(args.file, delimiter=",", dtype=np.uint8)

    LEGEND = {
        "FREE": 0,
        "WALL": 1,
        "OBSTACLE": 2,
        "EXIT": 3,
        "PERSON": 4
    }

    computed_distance_map = DistanceMap(geometry_plan, LEGEND, lambda_factor=1.5, obstacle_value=500)

    path_where_to_save = args.file.with_name(
        f"{args.file.stem}_distances_map.csv"
    )
    save_distance_map_csv(computed_distance_map.distance_map, path_where_to_save)