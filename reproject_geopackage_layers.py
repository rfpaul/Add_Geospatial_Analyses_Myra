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

"""Reproject every layer in a GeoPackage."""

#%% Package imports

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence, Union

import geopandas as gpd
import pyogrio
from pyproj import CRS


#%% Editable settings for IDE users

INPUT_GPKG = ""
TARGET_CRS = "EPSG:26916"
OUTPUT_GPKG = ""


#%% Function definitions

def load_crs(crs_input: Union[int, str]) -> CRS:
    """Load a CRS from an EPSG code, CRS string, WKT string, or .prj file."""

    if isinstance(crs_input, int):
        return CRS.from_epsg(crs_input)

    value = str(crs_input).strip()
    if os.path.isfile(value) and value.lower().endswith(".prj"):
        with open(value, "r", encoding="utf-8") as file_obj:
            return CRS.from_wkt(file_obj.read())

    return CRS.from_user_input(value)


def geopackage_layer_names(gpkg_path: str) -> list[str]:
    """Return layer names from a GeoPackage."""

    return [str(layer_info[0]) for layer_info in pyogrio.list_layers(gpkg_path)]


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


def reproject_geopackage_layers(
    input_gpkg: str,
    target_crs: Union[int, str],
    output_gpkg: Optional[str] = None,
) -> str:
    """Reproject all layers in a GeoPackage to target_crs."""

    target = load_crs(target_crs)
    output_gpkg = output_gpkg or input_gpkg

    for layer_name in geopackage_layer_names(input_gpkg):
        gdf = gpd.read_file(input_gpkg, layer=layer_name)
        if gdf.crs is None:
            raise ValueError(f"Layer {layer_name!r} has no CRS.")

        if CRS.from_user_input(gdf.crs) != target:
            print(f"Reprojecting {layer_name!r} from {gdf.crs} to {target.to_string()}...")
            gdf = gdf.to_crs(target)
        else:
            print(f"Layer {layer_name!r} already uses the target CRS.")

        write_geopackage_layer(gdf, output_gpkg, layer_name)

    return f"Reprojection complete. Saved to {output_gpkg}"


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(description="Reproject every layer in a GeoPackage.")
    parser.add_argument("--input-gpkg", required=True, help="Input GeoPackage.")
    parser.add_argument("--target-crs", required=True, help="Target CRS, such as EPSG:26916 or a .prj path.")
    parser.add_argument("--output-gpkg", default="", help="Output GeoPackage. Default: overwrite input.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    try:
        if argv:
            args = build_parser().parse_args(argv)
            message = reproject_geopackage_layers(
                input_gpkg=args.input_gpkg,
                target_crs=args.target_crs,
                output_gpkg=args.output_gpkg or None,
            )
        else:
            if not INPUT_GPKG or not TARGET_CRS:
                build_parser().print_help()
                print(
                    "\nNo command-line arguments were supplied. To run from an IDE, "
                    "fill in INPUT_GPKG and TARGET_CRS."
                )
                return 2

            message = reproject_geopackage_layers(
                input_gpkg=INPUT_GPKG,
                target_crs=TARGET_CRS,
                output_gpkg=OUTPUT_GPKG or None,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
