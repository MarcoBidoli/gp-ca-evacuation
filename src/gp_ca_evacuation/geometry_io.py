"""CSV input and output helpers for geometry and distance grids."""

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray


def load_geometry_csv(csv_path: str | Path) -> NDArray[np.uint8]:
    """Load a geometry grid from a comma-separated file."""
    return np.loadtxt(csv_path, delimiter=",", dtype=np.uint8, ndmin=2)


def save_distance_map_csv(
    distance_map: ArrayLike,
    csv_path: str | Path,
    fmt: str = "%.2f",
) -> None:
    """Save a distance grid to a comma-separated file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, distance_map, delimiter=",", fmt=fmt)
