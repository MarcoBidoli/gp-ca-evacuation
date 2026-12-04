from pathlib import Path

import numpy as np

from optimization4ai_h3_evacuation.geometry_io import (
    load_geometry_csv,
    save_distance_map_csv,
)


def test_load_geometry_csv(tmp_path: Path) -> None:
    expected = np.array(
        [
            [0, 3, 1],
            [2, 4, 0],
        ],
        dtype=np.uint8,
    )
    csv_path = tmp_path / "geometry.csv"
    np.savetxt(csv_path, expected, delimiter=",", fmt="%d")

    actual = load_geometry_csv(csv_path)

    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)


def test_distance_map_csv_round_trip(tmp_path: Path) -> None:
    expected = np.array(
        [
            [1.0, 2.5, 3.25],
            [500.0, 0.0, 12.75],
        ]
    )
    csv_path = tmp_path / "distances.csv"

    save_distance_map_csv(expected, csv_path)
    actual = np.loadtxt(csv_path, delimiter=",")

    np.testing.assert_array_equal(actual, expected)
