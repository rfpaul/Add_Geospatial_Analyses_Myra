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

"""Summarize intersecting watershed layers on a target polygon layer."""

#%% Package imports

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence

import geopandas as gpd


#%% Editable settings for IDE users

TARGET_FILE = ""
TARGET_LAYER = "NP_Sites"
WATERSHEDS_FILE = ""
OUTPUT_FILE = ""

# Each tuple is (watershed_layer_name, code_field_name).
WATERSHED_LEVELS = [
    ("WBDHU8", "huc8"),
    ("WBDHU12", "huc12"),
]

NAME_FIELD = "name"
OUTPUT_FIELD_SUFFIX = "Watersheds"
DELIMITER = ", "


#%% Function definitions

@dataclass(frozen=True)
class WatershedLevel:
    """One watershed layer and the field containing its HUC code."""

    layer_name: str
    code_field: str


def parse_watershed_level(text: str) -> WatershedLevel:
    """Parse a command-line watershed level in the form LAYER:CODE_FIELD."""

    if ":" not in text:
        raise argparse.ArgumentTypeError("Watershed levels must look like 'WBDHU8:huc8'.")
    layer_name, code_field = [part.strip() for part in text.split(":", 1)]
    if not layer_name or not code_field:
        raise argparse.ArgumentTypeError("Watershed layer and code field cannot be blank.")
    return WatershedLevel(layer_name=layer_name, code_field=code_field)


def watershed_levels_from_tuples(values: Sequence[tuple[str, str]]) -> List[WatershedLevel]:
    """Convert editable IDE tuples to WatershedLevel objects."""

    return [WatershedLevel(layer_name=str(layer), code_field=str(field)) for layer, field in values]


def default_output_field_name(code_field: str, suffix: str) -> str:
    """Create a readable output field name from a HUC code field."""

    return f"{code_field.upper().replace('HUC', 'HU')}_{suffix}"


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


def summarize_intersecting_watersheds(
    target_file: str,
    target_layer: str,
    watersheds_file: str,
    watershed_levels: Sequence[WatershedLevel],
    output_file: str,
    name_field: str = NAME_FIELD,
    output_field_suffix: str = OUTPUT_FIELD_SUFFIX,
    delimiter: str = DELIMITER,
) -> str:
    """Add comma-separated intersecting watershed names/codes to target features."""

    targets = gpd.read_file(target_file, layer=target_layer)
    if targets.empty:
        raise ValueError("Target layer has no features.")
    if targets.crs is None:
        raise ValueError("Target layer has no CRS.")

    for level in watershed_levels:
        print(f"Processing watershed layer {level.layer_name!r}...")
        watersheds = gpd.read_file(watersheds_file, layer=level.layer_name)

        if name_field not in watersheds.columns:
            raise KeyError(f"Name field {name_field!r} was not found in {level.layer_name!r}.")
        if level.code_field not in watersheds.columns:
            raise KeyError(f"Code field {level.code_field!r} was not found in {level.layer_name!r}.")
        if watersheds.crs is None:
            raise ValueError(f"Watershed layer {level.layer_name!r} has no CRS.")
        if watersheds.crs != targets.crs:
            watersheds = watersheds.to_crs(targets.crs)

        spatial_index = watersheds.sindex
        output_field = default_output_field_name(level.code_field, output_field_suffix)
        summaries: List[str] = []

        for position, (_, target) in enumerate(targets.iterrows(), start=1):
            geometry = target.geometry
            candidate_positions = list(spatial_index.intersection(geometry.bounds))
            candidates = watersheds.iloc[candidate_positions]
            intersecting = candidates[candidates.intersects(geometry)]

            formatted_values = []
            for _, watershed in intersecting.iterrows():
                name = str(watershed[name_field])
                code = str(watershed[level.code_field])
                formatted_values.append(name if name == code else f"{name} ({code})")

            summaries.append(delimiter.join(sorted(set(formatted_values))) if formatted_values else "")

            if position % 100 == 0:
                print(f"  Processed {position} target features...")

        targets[output_field] = summaries

    write_geopackage_layer(targets, output_file, target_layer)
    return f"Watershed summaries written to {output_file}"


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Add intersecting watershed summaries to target polygons."
    )
    parser.add_argument("--target-file", required=True, help="GeoPackage containing target polygons.")
    parser.add_argument("--target-layer", required=True, help="Target layer name.")
    parser.add_argument("--watersheds-file", required=True, help="GeoPackage containing watershed layers.")
    parser.add_argument("--output-file", required=True, help="Output GeoPackage.")
    parser.add_argument(
        "--watershed-level",
        action="append",
        type=parse_watershed_level,
        default=[],
        metavar="LAYER:CODE_FIELD",
        help="Watershed layer and code field. May be repeated. Default: WBDHU8:huc8 and WBDHU12:huc12.",
    )
    parser.add_argument("--name-field", default=NAME_FIELD, help=f"Watershed name field. Default: {NAME_FIELD}")
    parser.add_argument("--output-field-suffix", default=OUTPUT_FIELD_SUFFIX, help="Suffix for output fields.")
    parser.add_argument("--delimiter", default=DELIMITER, help="Delimiter for multiple watershed values.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    if argv:
        args = build_parser().parse_args(argv)
        message = summarize_intersecting_watersheds(
            target_file=args.target_file,
            target_layer=args.target_layer,
            watersheds_file=args.watersheds_file,
            watershed_levels=args.watershed_level or watershed_levels_from_tuples(WATERSHED_LEVELS),
            output_file=args.output_file,
            name_field=args.name_field,
            output_field_suffix=args.output_field_suffix,
            delimiter=args.delimiter,
        )
    else:
        if not TARGET_FILE or not WATERSHEDS_FILE or not OUTPUT_FILE:
            build_parser().print_help()
            print(
                "\nNo command-line arguments were supplied. To run from an IDE, "
                "fill in TARGET_FILE, WATERSHEDS_FILE, and OUTPUT_FILE."
            )
            return 2

        message = summarize_intersecting_watersheds(
            target_file=TARGET_FILE,
            target_layer=TARGET_LAYER,
            watersheds_file=WATERSHEDS_FILE,
            watershed_levels=watershed_levels_from_tuples(WATERSHED_LEVELS),
            output_file=OUTPUT_FILE,
            name_field=NAME_FIELD,
            output_field_suffix=OUTPUT_FIELD_SUFFIX,
            delimiter=DELIMITER,
        )

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
