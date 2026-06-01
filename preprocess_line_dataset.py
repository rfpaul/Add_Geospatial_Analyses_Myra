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

"""Preprocess a line dataset by reprojecting it and adding a class label."""

#%% Package imports

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence, Union

import geopandas as gpd
import pandas as pd
from pyproj import CRS


#%% Editable settings for IDE users

INPUT_FILE = ""
INPUT_LAYER = ""
OUTPUT_FILE = ""
OUTPUT_LAYER = ""

TARGET_CRS = "EPSG:26916"
CLASS_CODE_FIELD = "FC"
CLASS_TEXT_FIELD = "FC_TYPE"
ARTERIAL_THRESHOLD = 5.0
LOW_VALUE_LABEL = "Arterial Road"
HIGH_VALUE_LABEL = "Non-Arterial Road"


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


def infer_layer_name(path: str) -> str:
    """Create a simple layer name from an input filename."""

    base_name = os.path.splitext(os.path.basename(path))[0]
    return base_name.replace(" ", "_")


def add_numeric_class_label(
    gdf: gpd.GeoDataFrame,
    class_code_field: str = CLASS_CODE_FIELD,
    class_text_field: str = CLASS_TEXT_FIELD,
    arterial_threshold: float = ARTERIAL_THRESHOLD,
    low_value_label: str = LOW_VALUE_LABEL,
    high_value_label: str = HIGH_VALUE_LABEL,
) -> gpd.GeoDataFrame:
    """Add a text class field based on a numeric class code.

    The Nature Preserves road workflow treats FC values below 5 as arterial.
    Missing or non-numeric values are assigned the high-value label.
    """

    gdf = gdf.copy()
    if class_code_field not in gdf.columns:
        gdf[class_code_field] = pd.NA

    class_values = pd.to_numeric(gdf[class_code_field], errors="coerce")
    gdf[class_text_field] = [
        low_value_label
        if pd.notna(value) and float(value) < arterial_threshold
        else high_value_label
        for value in class_values
    ]
    return gdf


def write_geopackage_layer(
    gdf: gpd.GeoDataFrame,
    output_file: str,
    layer_name: str,
    geometry_name: str = "SHAPE",
) -> None:
    """Write one GeoPackage layer using the project's geometry column name."""

    output_gdf = gdf.rename_geometry(geometry_name)
    output_gdf.to_file(
        output_file,
        layer=layer_name,
        driver="GPKG",
        GEOMETRY_NAME=geometry_name,
    )


def preprocess_line_dataset(
    input_file: str,
    target_crs: Union[int, str],
    output_file: Optional[str] = None,
    input_layer: Optional[str] = None,
    output_layer: Optional[str] = None,
    class_code_field: str = CLASS_CODE_FIELD,
    class_text_field: str = CLASS_TEXT_FIELD,
    arterial_threshold: float = ARTERIAL_THRESHOLD,
    low_value_label: str = LOW_VALUE_LABEL,
    high_value_label: str = HIGH_VALUE_LABEL,
) -> str:
    """Read, reproject, classify, and write a line dataset."""

    read_kwargs = {"layer": input_layer} if input_layer else {}
    lines = gpd.read_file(input_file, **read_kwargs)

    if lines.empty:
        raise ValueError("Input dataset is empty.")
    if lines.crs is None:
        raise ValueError("Input dataset has no CRS. Define it before running.")

    target = load_crs(target_crs)
    if CRS.from_user_input(lines.crs) != target:
        lines = lines.to_crs(target)

    lines = add_numeric_class_label(
        lines,
        class_code_field=class_code_field,
        class_text_field=class_text_field,
        arterial_threshold=arterial_threshold,
        low_value_label=low_value_label,
        high_value_label=high_value_label,
    )

    if output_file is None:
        if os.path.splitext(input_file)[1].lower() == ".gpkg":
            output_file = input_file
        else:
            output_file = os.path.join(os.path.dirname(input_file), f"{infer_layer_name(input_file)}.gpkg")

    if output_layer is None:
        output_layer = input_layer or infer_layer_name(input_file)

    write_geopackage_layer(lines, output_file, output_layer)
    return (
        f"Wrote {len(lines):,} features to {output_file!r} "
        f"(layer={output_layer!r}, CRS={target.to_string()})"
    )


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Reproject a line dataset and add a numeric-code class label."
    )
    parser.add_argument("--input-file", required=True, help="Input line file, such as a Shapefile or GeoPackage.")
    parser.add_argument("--target-crs", required=True, help="Target CRS, such as EPSG:26916 or a .prj path.")
    parser.add_argument("--output-file", default="", help="Output GeoPackage. Default: input GPKG or alongside input.")
    parser.add_argument("--input-layer", default="", help="Input layer name for GeoPackage inputs.")
    parser.add_argument("--output-layer", default="", help="Output layer name. Default: inferred.")
    parser.add_argument("--class-code-field", default=CLASS_CODE_FIELD, help=f"Numeric class field. Default: {CLASS_CODE_FIELD}")
    parser.add_argument("--class-text-field", default=CLASS_TEXT_FIELD, help=f"Output class field. Default: {CLASS_TEXT_FIELD}")
    parser.add_argument("--threshold", type=float, default=ARTERIAL_THRESHOLD, help="Values below this get the low-value label.")
    parser.add_argument("--low-value-label", default=LOW_VALUE_LABEL, help="Label for values below threshold.")
    parser.add_argument("--high-value-label", default=HIGH_VALUE_LABEL, help="Label for values at/above threshold or missing.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    try:
        if argv:
            args = build_parser().parse_args(argv)
            message = preprocess_line_dataset(
                input_file=args.input_file,
                target_crs=args.target_crs,
                output_file=args.output_file or None,
                input_layer=args.input_layer or None,
                output_layer=args.output_layer or None,
                class_code_field=args.class_code_field,
                class_text_field=args.class_text_field,
                arterial_threshold=args.threshold,
                low_value_label=args.low_value_label,
                high_value_label=args.high_value_label,
            )
        else:
            if not INPUT_FILE or not TARGET_CRS:
                build_parser().print_help()
                print(
                    "\nNo command-line arguments were supplied. To run from an IDE, "
                    "fill in INPUT_FILE and TARGET_CRS."
                )
                return 2

            message = preprocess_line_dataset(
                input_file=INPUT_FILE,
                target_crs=TARGET_CRS,
                output_file=OUTPUT_FILE or None,
                input_layer=INPUT_LAYER or None,
                output_layer=OUTPUT_LAYER or None,
                class_code_field=CLASS_CODE_FIELD,
                class_text_field=CLASS_TEXT_FIELD,
                arterial_threshold=ARTERIAL_THRESHOLD,
                low_value_label=LOW_VALUE_LABEL,
                high_value_label=HIGH_VALUE_LABEL,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
