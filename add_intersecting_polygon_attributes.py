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

"""Join one polygon attribute onto a target layer based on spatial overlap."""

#%% Package imports

from __future__ import annotations

import argparse
import sys
from typing import Iterable, List, Optional, Sequence

import geopandas as gpd
import pandas as pd


#%% Editable settings for IDE users

TARGET_FILE = ""
TARGET_LAYER = "NP_Sites"
POLYGON_FILE = ""
POLYGON_LAYER = ""
SOURCE_FIELD = ""
OUTPUT_FIELD = ""
OUTPUT_FILE = ""
OUTPUT_LAYER = ""

JOIN_DELIMITER = ", "
SPATIAL_PREDICATE = "intersects"


#%% Function definitions

def unique_join(values: Iterable[object], join_delimiter: str) -> Optional[str]:
    """Join non-null unique values while preserving their first-seen order."""

    clean: List[str] = []
    for value in values:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        clean.append(str(value))

    if not clean:
        return None

    return join_delimiter.join(dict.fromkeys(clean))


def join_polygon_attribute_to_targets(
    targets: gpd.GeoDataFrame,
    polygon_file: str,
    polygon_layer: str,
    source_field: str,
    output_field: str,
    join_delimiter: str = JOIN_DELIMITER,
    predicate: str = SPATIAL_PREDICATE,
) -> gpd.GeoDataFrame:
    """Join one polygon attribute to every target feature it intersects."""

    if targets.crs is None:
        raise ValueError("Target layer has no CRS; cannot perform spatial operations.")

    targets = targets.copy()
    target_geometry_column = targets.geometry.name
    polygons = gpd.read_file(polygon_file, layer=polygon_layer)

    if polygons.empty:
        targets[output_field] = None
        return targets

    if source_field not in polygons.columns:
        raise KeyError(
            f"Field {source_field!r} was not found in layer {polygon_layer!r}. "
            f"Available fields: {list(polygons.columns)}"
        )

    if polygons.crs is None:
        raise ValueError(f"Polygon layer {polygon_layer!r} has no CRS.")
    if polygons.crs != targets.crs:
        polygons = polygons.to_crs(targets.crs)

    polygon_subset = polygons[[source_field, polygons.geometry.name]]

    # GeoPandas renamed the spatial predicate argument from op to predicate.
    # The try/except keeps this script usable with older installed versions.
    try:
        joined = gpd.sjoin(
            targets[[target_geometry_column]],
            polygon_subset,
            how="left",
            predicate=predicate,
        )
    except TypeError:
        joined = gpd.sjoin(
            targets[[target_geometry_column]],
            polygon_subset,
            how="left",
            op=predicate,
        )

    grouped = (
        joined.groupby(joined.index)[source_field]
        .apply(lambda values: unique_join(values.tolist(), join_delimiter))
    )
    targets[output_field] = grouped.reindex(targets.index)
    return targets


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


def add_intersecting_polygon_attribute(
    target_file: str,
    target_layer: str,
    polygon_file: str,
    polygon_layer: str,
    source_field: str,
    output_field: str,
    output_file: str,
    output_layer: Optional[str] = None,
    join_delimiter: str = JOIN_DELIMITER,
    predicate: str = SPATIAL_PREDICATE,
) -> str:
    """Read a target layer, add one intersecting polygon field, and write output."""

    targets = gpd.read_file(target_file, layer=target_layer)
    if targets.empty:
        raise ValueError("Target layer has no features.")

    updated = join_polygon_attribute_to_targets(
        targets=targets,
        polygon_file=polygon_file,
        polygon_layer=polygon_layer,
        source_field=source_field,
        output_field=output_field,
        join_delimiter=join_delimiter,
        predicate=predicate,
    )

    write_geopackage_layer(updated, output_file, output_layer or target_layer)
    return f"Added {output_field!r} and wrote layer {output_layer or target_layer!r} to {output_file}"


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Join one attribute from intersecting polygons to a target layer."
    )
    parser.add_argument("--target-file", required=True, help="GeoPackage containing target features.")
    parser.add_argument("--target-layer", required=True, help="Target layer name.")
    parser.add_argument("--polygon-file", required=True, help="Polygon file containing source attributes.")
    parser.add_argument("--polygon-layer", required=True, help="Polygon layer name.")
    parser.add_argument("--source-field", required=True, help="Field to read from intersecting polygons.")
    parser.add_argument("--output-field", required=True, help="Field to create on target features.")
    parser.add_argument("--output-file", required=True, help="Output GeoPackage.")
    parser.add_argument("--output-layer", default="", help="Output layer name. Default: target layer.")
    parser.add_argument("--delimiter", default=JOIN_DELIMITER, help="Delimiter for multiple values.")
    parser.add_argument("--predicate", default=SPATIAL_PREDICATE, help="Spatial predicate, such as intersects.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    if argv:
        args = build_parser().parse_args(argv)
        message = add_intersecting_polygon_attribute(
            target_file=args.target_file,
            target_layer=args.target_layer,
            polygon_file=args.polygon_file,
            polygon_layer=args.polygon_layer,
            source_field=args.source_field,
            output_field=args.output_field,
            output_file=args.output_file,
            output_layer=args.output_layer or None,
            join_delimiter=args.delimiter,
            predicate=args.predicate,
        )
    else:
        if not TARGET_FILE or not POLYGON_FILE or not OUTPUT_FILE or not SOURCE_FIELD or not OUTPUT_FIELD:
            build_parser().print_help()
            print(
                "\nNo command-line arguments were supplied. To run from an IDE, "
                "fill in TARGET_FILE, POLYGON_FILE, SOURCE_FIELD, OUTPUT_FIELD, "
                "and OUTPUT_FILE."
            )
            return 2

        message = add_intersecting_polygon_attribute(
            target_file=TARGET_FILE,
            target_layer=TARGET_LAYER,
            polygon_file=POLYGON_FILE,
            polygon_layer=POLYGON_LAYER,
            source_field=SOURCE_FIELD,
            output_field=OUTPUT_FIELD,
            output_file=OUTPUT_FILE,
            output_layer=OUTPUT_LAYER or None,
            join_delimiter=JOIN_DELIMITER,
            predicate=SPATIAL_PREDICATE,
        )

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
