"""CLI orchestration for creating a distance map from a geometry CSV."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from optimization4ai_h3_evacuation.cell_types import LEGEND
from optimization4ai_h3_evacuation.distance_field import DistanceMap
from optimization4ai_h3_evacuation.geometry_io import (
    load_geometry_csv,
    save_distance_map_csv,
)

DEFAULT_GEOMETRY_FILE = (
    Path(__file__).resolve().parents[2] / "data" / "h3_geometry.csv"
)


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser without parsing process arguments."""
    parser = argparse.ArgumentParser(
        description="Compute a distance map from a geometry CSV."
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_GEOMETRY_FILE,
        help="Geometry CSV to process.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for saving the computed distance map as CSV.",
    )
    return parser


def create_distance_map_from_csv(
    geometry_path: str | Path,
    output_path: str | Path | None = None,
) -> DistanceMap:
    """Load geometry, compute its distance map, and optionally save it."""
    geometry = load_geometry_csv(geometry_path)
    distance_map = DistanceMap(
        geometry,
        LEGEND,
        lambda_factor=1.5,
        obstacle_value=500.0,
    )
    if output_path is not None:
        save_distance_map_csv(distance_map.distance_map, output_path)
    return distance_map


def main(argv: Sequence[str] | None = None) -> None:
    """Run the distance-map command-line interface."""
    args = build_argument_parser().parse_args(argv)
    create_distance_map_from_csv(args.file, args.output)


if __name__ == "__main__":
    main()