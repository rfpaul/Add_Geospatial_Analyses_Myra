#!/usr/bin/env python3
# Copyright (C) 2026 The Board of Trustees of the University of Illinois
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
# Created and maintained by Robert Paul with assistance from ChatGPT Codex v5.5.

"""Add min/max values from intersecting polygons with text range labels.

Example range labels:

* "0 - 50"
* "< 50"
* "> 300"
* "no drift"

The defaults preserve the drift-thickness fields used by the Nature Preserves
project, but the input field and output field names can be changed for other
polygon range layers.
"""

#%% Package imports

from __future__ import annotations

import argparse
import re
import sys
from typing import Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd


#%% Editable settings for IDE users

TARGET_FILE = ""
TARGET_LAYER = "NP_Sites"
RANGE_POLYGON_FILE = ""
RANGE_POLYGON_LAYER = ""
OUTPUT_FILE = ""

RANGE_FIELD = "RANGE"
OUTPUT_MIN_FIELD = "Drift_Min"
OUTPUT_MAX_FIELD = "Drift_Max"
NO_DATA_LABEL = "no drift"


#%% Function definitions

def parse_range_string(
    range_text: object,
    no_data_label: str = NO_DATA_LABEL,
) -> Tuple[float, float]:
    """Convert a human-readable range label to numeric minimum and maximum.

    Values that cannot be interpreted return (nan, nan). This keeps the script
    from crashing on unexpected labels while still making missing output easy
    to find.
    """

    if range_text is None or (isinstance(range_text, float) and pd.isna(range_text)):
        return (np.nan, np.nan)

    text = str(range_text).strip().lower()
    if not text or text == no_data_label.strip().lower():
        return (np.nan, np.nan)

    # Less-than and greater-than labels are common in geologic range maps.
    if text.startswith("<"):
        max_value = _parse_first_number(text[1:])
        return (0.0, max_value) if max_value is not None else (np.nan, np.nan)

    if text.startswith(">"):
        min_value = _parse_first_number(text[1:])
        return (min_value, np.nan) if min_value is not None else (np.nan, np.nan)

    # Accept "10 - 20", "10-20", and similar spacing variants.
    range_match = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)\s*$", text)
    if range_match:
        return (float(range_match.group(1)), float(range_match.group(2)))

    single_value = _parse_first_number(text)
    if single_value is not None:
        return (single_value, single_value)

    return (np.nan, np.nan)


def _parse_first_number(text: str) -> Optional[float]:
    """Return the first numeric value in text, or None if no number is present."""

    match = re.search(r"-?\d+(?:\.\d+)?", str(text))
    if not match:
        return None
    return float(match.group(0))


def write_geopackage_layer(
    gdf: gpd.GeoDataFrame,
    output_file: str,
    layer_name: str,
    geometry_name: str = "SHAPE",
    fid_name: str = "OBJECTID",
) -> None:
    """Write one GeoPackage layer using the project's ESRI-friendly names."""

    output_gdf = gdf.rename_geometry(geometry_name)
    output_gdf.to_file(
        output_file,
        layer=layer_name,
        driver="GPKG",
        GEOMETRY_NAME=geometry_name,
        FID=fid_name,
    )


def add_intersecting_range_statistics(
    target_file: str,
    target_layer: str,
    range_polygon_file: str,
    range_polygon_layer: str,
    output_file: str,
    range_field: str = RANGE_FIELD,
    output_min_field: str = OUTPUT_MIN_FIELD,
    output_max_field: str = OUTPUT_MAX_FIELD,
    no_data_label: str = NO_DATA_LABEL,
) -> str:
    """Add min/max values from intersecting range polygons to target features."""

    targets = gpd.read_file(target_file, layer=target_layer)
    ranges = gpd.read_file(range_polygon_file, layer=range_polygon_layer)

    if targets.empty:
        raise ValueError("Target layer has no features.")
    if targets.crs is None:
        raise ValueError("Target layer has no CRS.")
    if ranges.crs is None:
        raise ValueError("Range polygon layer has no CRS.")
    if range_field not in ranges.columns:
        raise KeyError(f"Range field {range_field!r} was not found in the polygon layer.")

    if targets.crs != ranges.crs:
        ranges = ranges.to_crs(targets.crs)

    # Spatially join range polygons to target geometries. The target geometry is
    # enough here because we only need to know which target each range intersects.
    joined = gpd.sjoin(
        ranges[[range_field, ranges.geometry.name]],
        targets[[targets.geometry.name]],
        how="inner",
        predicate="intersects",
    )

    if joined.empty:
        targets[output_min_field] = np.nan
        targets[output_max_field] = np.nan
    else:
        joined[[output_min_field, output_max_field]] = joined[range_field].apply(
            lambda value: pd.Series(parse_range_string(value, no_data_label=no_data_label))
        )
        range_stats = joined.groupby(joined.index_right).agg(
            {
                output_min_field: "min",
                output_max_field: "max",
            }
        )

        for column in [output_min_field, output_max_field]:
            if column in targets.columns:
                targets = targets.drop(columns=[column])

        targets = targets.join(range_stats, how="left")

    write_geopackage_layer(targets, output_file, target_layer)
    return (
        f"Range statistics added to layer {target_layer!r} and written to "
        f"{output_file}"
    )


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Add min/max values from intersecting polygon range labels."
    )
    parser.add_argument("--target-file", required=True, help="GeoPackage containing the target features.")
    parser.add_argument("--target-layer", required=True, help="Target layer name.")
    parser.add_argument("--range-polygon-file", required=True, help="Polygon file containing range labels.")
    parser.add_argument("--range-polygon-layer", required=True, help="Range polygon layer name.")
    parser.add_argument("--output-file", required=True, help="Output GeoPackage.")
    parser.add_argument("--range-field", default=RANGE_FIELD, help=f"Range label field. Default: {RANGE_FIELD}")
    parser.add_argument("--output-min-field", default=OUTPUT_MIN_FIELD, help="Output minimum field name.")
    parser.add_argument("--output-max-field", default=OUTPUT_MAX_FIELD, help="Output maximum field name.")
    parser.add_argument("--no-data-label", default=NO_DATA_LABEL, help="Text label treated as no numeric data.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    if argv:
        args = build_parser().parse_args(argv)
        message = add_intersecting_range_statistics(
            target_file=args.target_file,
            target_layer=args.target_layer,
            range_polygon_file=args.range_polygon_file,
            range_polygon_layer=args.range_polygon_layer,
            output_file=args.output_file,
            range_field=args.range_field,
            output_min_field=args.output_min_field,
            output_max_field=args.output_max_field,
            no_data_label=args.no_data_label,
        )
    else:
        if not TARGET_FILE or not RANGE_POLYGON_FILE or not OUTPUT_FILE:
            build_parser().print_help()
            print(
                "\nNo command-line arguments were supplied. To run from an IDE, "
                "fill in TARGET_FILE, RANGE_POLYGON_FILE, and OUTPUT_FILE."
            )
            return 2

        message = add_intersecting_range_statistics(
            target_file=TARGET_FILE,
            target_layer=TARGET_LAYER,
            range_polygon_file=RANGE_POLYGON_FILE,
            range_polygon_layer=RANGE_POLYGON_LAYER,
            output_file=OUTPUT_FILE,
            range_field=RANGE_FIELD,
            output_min_field=OUTPUT_MIN_FIELD,
            output_max_field=OUTPUT_MAX_FIELD,
            no_data_label=NO_DATA_LABEL,
        )

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
