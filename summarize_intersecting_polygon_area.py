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

"""Summarize intersecting polygon attributes by percent area."""

#%% Package imports

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Sequence

import geopandas as gpd
import pandas as pd


#%% Editable settings for IDE users

TARGET_FILE = ""
TARGET_LAYER = "NPs_Flagged_for_SVAs"
OVERLAY_FILE = ""
OVERLAY_LAYER = "IL_SSURGO_UTM_16N"
OUTPUT_FILE = ""
OUTPUT_LAYER = ""

SITE_ID_FIELD = "INPC_NUMBE"
SUMMARY_FIELD_SUFFIX = "summary"
NO_DATA_LABEL = "No data"

# SSURGO fields used in the Nature Preserves workflow. Replace or shorten this
# list when using the script for other polygon overlay layers.
ATTRIBUTES = [
    "musym",
    "mukey",
    "muname",
    "compname",
    "compkind",
    "taxsuborder",
    "taxorder",
    "taxgrtgroup",
    "taxclname",
    "hydgrpdcd",
    "erocl",
    "runoff",
    "drclassdcd",
    "slopegradwta",
    "slopegraddcp",
]


#%% Function definitions

def split_csv(value: str) -> List[str]:
    """Return a clean list from a comma-separated command-line value."""

    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def load_polygon_layers(
    target_file: str,
    target_layer: str,
    overlay_file: str,
    overlay_layer: str,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Read target and overlay polygon layers and align their CRS."""

    targets = gpd.read_file(target_file, layer=target_layer)
    overlays = gpd.read_file(overlay_file, layer=overlay_layer)

    if targets.empty:
        raise ValueError("Target layer has no features.")
    if overlays.empty:
        raise ValueError("Overlay layer has no features.")
    if targets.crs is None:
        raise ValueError("Target layer has no CRS.")
    if overlays.crs is None:
        raise ValueError("Overlay layer has no CRS.")
    if targets.crs != overlays.crs:
        print("CRS mismatch; reprojecting overlay layer to match target layer.")
        overlays = overlays.to_crs(targets.crs)

    return targets, overlays


def add_working_target_id(
    targets: gpd.GeoDataFrame,
    site_id_field: Optional[str],
) -> tuple[gpd.GeoDataFrame, str, bool]:
    """Ensure there is an ID field suitable for grouping overlay results."""

    targets = targets.copy()
    if site_id_field and site_id_field in targets.columns:
        return targets, site_id_field, False

    working_field = "_target_id"
    targets[working_field] = targets.index.astype(str)
    return targets, working_field, True


def calculate_intersections(
    targets: gpd.GeoDataFrame,
    overlays: gpd.GeoDataFrame,
    attributes: Sequence[str],
    target_id_field: str,
) -> gpd.GeoDataFrame:
    """Intersect target polygons with overlay polygons and calculate areas."""

    overlay_columns = [attribute for attribute in attributes if attribute in overlays.columns]
    if not overlay_columns:
        raise ValueError("None of the requested attributes were found in the overlay layer.")

    overlay_subset = overlays[overlay_columns + [overlays.geometry.name]].copy()
    overlay_subset = overlay_subset.rename(
        columns={column: f"overlay_{column}" for column in overlay_columns}
    )

    target_subset = targets[[target_id_field, targets.geometry.name]].copy()
    intersections = gpd.overlay(target_subset, overlay_subset, how="intersection")
    if intersections.empty:
        return intersections

    intersections["_intersection_area"] = intersections.geometry.area
    return intersections


def summarize_percent_area(
    targets: gpd.GeoDataFrame,
    intersections: gpd.GeoDataFrame,
    attributes: Sequence[str],
    target_id_field: str,
    summary_field_suffix: str = SUMMARY_FIELD_SUFFIX,
    no_data_label: str = NO_DATA_LABEL,
) -> gpd.GeoDataFrame:
    """Create one text summary field per requested overlay attribute."""

    result = targets.copy()
    target_areas = targets.set_index(target_id_field).geometry.area.to_dict()

    for attribute in attributes:
        overlay_field = f"overlay_{attribute}"
        output_field = f"{attribute}_{summary_field_suffix}"
        print(f"Summarizing {attribute!r} into {output_field!r}...")

        if intersections.empty or overlay_field not in intersections.columns:
            result[output_field] = no_data_label
            continue

        grouped = (
            intersections.groupby([target_id_field, overlay_field])["_intersection_area"]
            .sum()
            .reset_index()
        )
        grouped["percentage"] = grouped.apply(
            lambda row: (row["_intersection_area"] / target_areas[row[target_id_field]]) * 100
            if target_areas.get(row[target_id_field], 0) > 0
            else 0.0,
            axis=1,
        )

        summaries = {}
        for target_id, group in grouped.groupby(target_id_field):
            parts = [
                f"{row[overlay_field]} ({row['percentage']:.1f}%)"
                for _, row in group.sort_values("percentage", ascending=False).iterrows()
            ]
            summaries[target_id] = "\n".join(parts) if parts else no_data_label

        result[output_field] = result[target_id_field].map(summaries).fillna(no_data_label)

    return result


def write_geopackage_layer(
    gdf: gpd.GeoDataFrame,
    output_file: str,
    layer_name: str,
    geometry_name: str = "SHAPE",
    fid_name: str = "OBJECTID",
) -> None:
    """Write one GeoPackage layer using the project's ESRI-friendly names."""

    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    output_gdf = gdf.rename_geometry(geometry_name)
    output_gdf.to_file(
        output_file,
        layer=layer_name,
        driver="GPKG",
        GEOMETRY_NAME=geometry_name,
        FID=fid_name,
    )


def summarize_intersecting_polygon_area(
    target_file: str,
    target_layer: str,
    overlay_file: str,
    overlay_layer: str,
    attributes: Sequence[str],
    output_file: Optional[str] = None,
    output_layer: Optional[str] = None,
    site_id_field: Optional[str] = SITE_ID_FIELD,
    summary_field_suffix: str = SUMMARY_FIELD_SUFFIX,
    no_data_label: str = NO_DATA_LABEL,
) -> str:
    """Calculate percent-area summaries and write the updated target layer."""

    output_file = output_file or target_file
    output_layer = output_layer or target_layer

    targets, overlays = load_polygon_layers(target_file, target_layer, overlay_file, overlay_layer)
    targets, target_id_field, created_temp_id = add_working_target_id(targets, site_id_field)

    missing_attributes = [attribute for attribute in attributes if attribute not in overlays.columns]
    if missing_attributes:
        print(f"Warning: attributes not found and skipped: {', '.join(missing_attributes)}")

    attributes_to_use = [attribute for attribute in attributes if attribute in overlays.columns]
    intersections = calculate_intersections(
        targets=targets,
        overlays=overlays,
        attributes=attributes_to_use,
        target_id_field=target_id_field,
    )
    result = summarize_percent_area(
        targets=targets,
        intersections=intersections,
        attributes=attributes_to_use,
        target_id_field=target_id_field,
        summary_field_suffix=summary_field_suffix,
        no_data_label=no_data_label,
    )

    if created_temp_id and target_id_field in result.columns:
        result = result.drop(columns=[target_id_field])

    write_geopackage_layer(result, output_file, output_layer)
    return f"Polygon area summaries written to layer {output_layer!r} in {output_file}"


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Summarize intersecting polygon attributes by percent area."
    )
    parser.add_argument("--target-file", required=True, help="GeoPackage containing target polygons.")
    parser.add_argument("--target-layer", required=True, help="Target layer name.")
    parser.add_argument("--overlay-file", required=True, help="Polygon overlay file.")
    parser.add_argument("--overlay-layer", required=True, help="Polygon overlay layer name.")
    parser.add_argument("--output-file", default="", help="Output GeoPackage. Default: target file.")
    parser.add_argument("--output-layer", default="", help="Output layer. Default: target layer.")
    parser.add_argument("--site-id-field", default=SITE_ID_FIELD, help=f"Target ID field. Default: {SITE_ID_FIELD}")
    parser.add_argument("--attributes", default="", help="Comma-separated attributes to summarize.")
    parser.add_argument("--attribute", action="append", default=[], help="Attribute to summarize. May be repeated.")
    parser.add_argument("--summary-field-suffix", default=SUMMARY_FIELD_SUFFIX, help="Suffix for output summary fields.")
    parser.add_argument("--no-data-label", default=NO_DATA_LABEL, help="Text for targets with no overlay data.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    try:
        if argv:
            args = build_parser().parse_args(argv)
            attributes = args.attribute or split_csv(args.attributes) or ATTRIBUTES
            message = summarize_intersecting_polygon_area(
                target_file=args.target_file,
                target_layer=args.target_layer,
                overlay_file=args.overlay_file,
                overlay_layer=args.overlay_layer,
                attributes=attributes,
                output_file=args.output_file or None,
                output_layer=args.output_layer or None,
                site_id_field=args.site_id_field or None,
                summary_field_suffix=args.summary_field_suffix,
                no_data_label=args.no_data_label,
            )
        else:
            if not TARGET_FILE or not OVERLAY_FILE:
                build_parser().print_help()
                print(
                    "\nNo command-line arguments were supplied. To run from an IDE, "
                    "fill in TARGET_FILE and OVERLAY_FILE."
                )
                return 2

            message = summarize_intersecting_polygon_area(
                target_file=TARGET_FILE,
                target_layer=TARGET_LAYER,
                overlay_file=OVERLAY_FILE,
                overlay_layer=OVERLAY_LAYER,
                attributes=ATTRIBUTES,
                output_file=OUTPUT_FILE or None,
                output_layer=OUTPUT_LAYER or None,
                site_id_field=SITE_ID_FIELD,
                summary_field_suffix=SUMMARY_FIELD_SUFFIX,
                no_data_label=NO_DATA_LABEL,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
