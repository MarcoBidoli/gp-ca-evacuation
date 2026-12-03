from pathlib import Path
import numpy as np

from optimization4ai_h3_evacuation.distance_field import DistanceMap

def save_distance_map_csv(distance_map: np.ndarray, csv_path: str | Path, fmt: str = "%.2f") -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, distance_map, delimiter=",", fmt=fmt)

if __name__ == "__main__":
    h3_map = np.loadtxt("data/h3_geometry.csv", delimiter=",", dtype=np.uint8)

    LEGEND = {
        "FREE": 0,
        "WALL": 1,
        "OBSTACLE": 2,
        "EXIT": 3,
        "PERSON": 4
    }

    h3_distance_map = DistanceMap(h3_map, LEGEND, lambda_factor=1.5, obstacle_value=500)
    print("Distance from exit of (12, 12):", h3_distance_map.get_distance((12, 12)))
    save_distance_map_csv(h3_distance_map.distance_map, "data/h3_distances_map.csv")
