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

"""Export updated polygon features that are new or have changed geometry.

This script is intended for update datasets that contain more than one kind of
protected land. It first filters the updated dataset to the features of
interest, then matches those filtered features to an existing dataset using a
stable attribute such as MANAGED__1 or SHAPE_ID. It exports:

* filtered updated features with no stable-attribute match in the existing data
* filtered updated features whose stable-attribute match has changed geometry

It does not assign temporary INPC_NUMBE values. Features with INPC_NUMBE="NP?"
are left exactly as they appear in the updated source data.
"""

#%% Package imports

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import geopandas as gpd
import pandas as pd
from pyproj import CRS


#%% Editable settings for IDE users

UPDATED_FEATURES_FILE = ""
UPDATED_FEATURES_LAYER = ""
EXISTING_FEATURES_FILE = ""
EXISTING_FEATURES_LAYER = "NPs_Flagged_for_SVAs"
OUTPUT_FILE = "changed_polygon_features.gpkg"
OUTPUT_LAYER = ""

# Filter settings. The default keeps the old Nature Preserves behavior of
# looking for "NP" in INPC_NUMBE, which also keeps provisional "NP?" records.
# For other update datasets, change these to something like:
#   FILTER_FIELD = "TYPE"
#   FILTER_TEXT = "Nature Preserve"
FILTER_FIELD = "INPC_NUMBE"
FILTER_TEXT = "NP"
FILTER_USES_REGEX = False
FILTER_CASE_SENSITIVE = False

# Attribute used to match the same protected land across old and updated data.
# This should be stable even when INPC_NUMBE is missing, provisional, or changed.
MATCH_FIELD = "MANAGED__1"
MATCH_CASE_SENSITIVE = False

# Output behavior. "changed_only" writes new and geometry-changed records.
# "all_filtered" writes every filtered updated record and labels its status.
EXPORT_MODE = "changed_only"
ADD_STATUS_FIELDS = True

# Geometry comparison settings. If COMPARISON_CRS is blank, the script compares
# in the updated layer CRS when it is projected, otherwise it uses EPSG:3857.
# MATCH_DISTANCE_TOLERANCE is measured in that comparison CRS.
COMPARISON_CRS = ""
MATCH_DISTANCE_TOLERANCE = 2.5


#%% Text, filtering, and matching helpers

def clean_text(value: object) -> str:
    """Return a stripped string, using blank text for null values."""

    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def normalize_match_value(value: object, case_sensitive: bool = False) -> str:
    """Normalize a stable match value without changing the source dataframe."""

    text = clean_text(value)
    return text if case_sensitive else text.upper()


def filter_by_text_match(
    gdf: gpd.GeoDataFrame,
    filter_field: str,
    filter_text: str,
    use_regex: bool = False,
    case_sensitive: bool = False,
) -> gpd.GeoDataFrame:
    """Return features whose filter_field contains filter_text.

    By default, filter_text is treated as regular text, not a regular
    expression. This is easier for most users and avoids surprises from
    characters like "." or "?" having special regex meanings.
    """

    if not filter_field or not filter_text:
        return gdf.copy()

    if filter_field not in gdf.columns:
        raise KeyError(f"Filter field {filter_field!r} was not found.")

    pattern = filter_text if use_regex else re.escape(filter_text)
    values = gdf[filter_field].astype("string")
    mask = values.str.contains(
        pattern,
        case=case_sensitive,
        regex=True,
        na=False,
    )
    return gdf[mask].copy()


def duplicate_nonblank_values(
    gdf: gpd.GeoDataFrame,
    field: str,
    case_sensitive: bool,
) -> List[str]:
    """Return nonblank match values that occur more than once."""

    normalized = gdf[field].apply(
        lambda value: normalize_match_value(value, case_sensitive=case_sensitive)
    )
    normalized = normalized[normalized != ""]
    counts = normalized.value_counts()
    return counts[counts > 1].index.tolist()


def require_match_field(
    updated_features: gpd.GeoDataFrame,
    existing_features: gpd.GeoDataFrame,
    match_field: str,
    case_sensitive: bool,
) -> None:
    """Validate that the requested stable match field is present and unique."""

    for label, gdf in [
        ("updated features", updated_features),
        ("existing features", existing_features),
    ]:
        if match_field not in gdf.columns:
            raise KeyError(f"Match field {match_field!r} was not found in {label}.")

        duplicates = duplicate_nonblank_values(
            gdf,
            field=match_field,
            case_sensitive=case_sensitive,
        )
        if duplicates:
            preview = ", ".join(duplicates[:5])
            raise ValueError(
                f"Match field {match_field!r} must be unique in {label}. "
                f"Duplicate value(s): {preview}"
            )


def build_existing_geometry_lookup(
    existing_features: gpd.GeoDataFrame,
    match_field: str,
    case_sensitive: bool,
) -> Dict[str, object]:
    """Create {stable_match_value: existing_geometry} for nonblank keys."""

    lookup: Dict[str, object] = {}
    for _, row in existing_features.iterrows():
        match_value = normalize_match_value(row[match_field], case_sensitive=case_sensitive)
        if match_value:
            lookup[match_value] = row.geometry
    return lookup


#%% Geometry helpers

def read_vector(path: str, layer: Optional[str] = None) -> gpd.GeoDataFrame:
    """Read a vector file, optionally using a named layer."""

    if layer:
        return gpd.read_file(path, layer=layer)
    return gpd.read_file(path)


def choose_comparison_crs(
    updated_crs,
    comparison_crs: Optional[str] = None,
) -> CRS:
    """Choose a projected CRS for geometry distance comparisons."""

    if comparison_crs:
        return CRS.from_user_input(comparison_crs)

    source_crs = CRS.from_user_input(updated_crs)
    if source_crs.is_projected:
        return source_crs

    return CRS.from_epsg(3857)


def safe_geometry_distance(geometry_a, geometry_b) -> float:
    """Return Hausdorff distance, or infinity when either geometry is missing."""

    if geometry_a is None or geometry_b is None:
        return float("inf")
    try:
        if pd.isna(geometry_a) or pd.isna(geometry_b):
            return float("inf")
    except (TypeError, ValueError):
        pass
    if getattr(geometry_a, "is_empty", False) or getattr(geometry_b, "is_empty", False):
        return float("inf")
    return float(geometry_a.hausdorff_distance(geometry_b))


def write_geopackage_layer(
    gdf: gpd.GeoDataFrame,
    output_file: str,
    layer_name: str,
    geometry_name: str = "SHAPE",
    fid_name: str = "OBJECTID",
) -> None:
    """Write one GeoPackage layer using the project's ESRI-friendly names."""

    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    output_gdf = gdf.rename_geometry(geometry_name)
    output_gdf.to_file(
        path,
        driver="GPKG",
        layer=layer_name,
        GEOMETRY_NAME=geometry_name,
        FID=fid_name,
    )


#%% Main workflow

def classify_updated_features(
    updated_features: gpd.GeoDataFrame,
    existing_features: gpd.GeoDataFrame,
    match_field: str,
    match_case_sensitive: bool = MATCH_CASE_SENSITIVE,
    comparison_crs: Optional[str] = COMPARISON_CRS,
    match_distance_tolerance: float = MATCH_DISTANCE_TOLERANCE,
) -> gpd.GeoDataFrame:
    """Add change-status columns to filtered updated features."""

    require_match_field(
        updated_features=updated_features,
        existing_features=existing_features,
        match_field=match_field,
        case_sensitive=match_case_sensitive,
    )

    chosen_crs = choose_comparison_crs(updated_features.crs, comparison_crs)
    updated_compare = updated_features.to_crs(chosen_crs)
    existing_compare = existing_features.to_crs(chosen_crs)
    existing_lookup = build_existing_geometry_lookup(
        existing_compare,
        match_field=match_field,
        case_sensitive=match_case_sensitive,
    )

    statuses: List[str] = []
    match_values: List[str] = []
    geometry_distances: List[Optional[float]] = []

    for index, row in updated_compare.iterrows():
        match_value = normalize_match_value(
            row[match_field],
            case_sensitive=match_case_sensitive,
        )
        match_values.append(match_value)

        if not match_value or match_value not in existing_lookup:
            statuses.append("new_filtered_feature")
            geometry_distances.append(None)
            continue

        distance = safe_geometry_distance(row.geometry, existing_lookup[match_value])
        geometry_distances.append(distance)
        if distance > match_distance_tolerance:
            statuses.append("changed_geometry")
        else:
            statuses.append("unchanged_geometry")

    classified = updated_features.copy()
    classified["Change_Status"] = statuses
    classified["Match_Value"] = match_values
    classified["Geometry_Diff"] = geometry_distances
    return classified


def export_changed_polygon_features(
    updated_features_file: str,
    existing_features_file: str,
    output_file: str = OUTPUT_FILE,
    updated_features_layer: Optional[str] = None,
    existing_features_layer: str = EXISTING_FEATURES_LAYER,
    output_layer: Optional[str] = None,
    filter_field: str = FILTER_FIELD,
    filter_text: str = FILTER_TEXT,
    filter_uses_regex: bool = FILTER_USES_REGEX,
    filter_case_sensitive: bool = FILTER_CASE_SENSITIVE,
    match_field: str = MATCH_FIELD,
    match_case_sensitive: bool = MATCH_CASE_SENSITIVE,
    export_mode: str = EXPORT_MODE,
    add_status_fields: bool = ADD_STATUS_FIELDS,
    comparison_crs: Optional[str] = COMPARISON_CRS,
    match_distance_tolerance: float = MATCH_DISTANCE_TOLERANCE,
) -> str:
    """Filter updated polygons, compare them by stable key, and write output."""

    updated_features = read_vector(updated_features_file, updated_features_layer)
    existing_features = gpd.read_file(existing_features_file, layer=existing_features_layer)

    if updated_features.empty:
        raise ValueError("Updated features layer has no features.")
    if existing_features.empty:
        raise ValueError("Existing features layer has no features.")
    if updated_features.crs is None:
        raise ValueError("Updated features layer has no CRS.")
    if existing_features.crs is None:
        raise ValueError("Existing features layer has no CRS.")

    filtered_updated = filter_by_text_match(
        updated_features,
        filter_field=filter_field,
        filter_text=filter_text,
        use_regex=filter_uses_regex,
        case_sensitive=filter_case_sensitive,
    )

    if filtered_updated.empty:
        raise ValueError(
            f"No updated features matched {filter_field!r} using text {filter_text!r}."
        )

    classified = classify_updated_features(
        updated_features=filtered_updated,
        existing_features=existing_features,
        match_field=match_field,
        match_case_sensitive=match_case_sensitive,
        comparison_crs=comparison_crs or None,
        match_distance_tolerance=match_distance_tolerance,
    )

    if export_mode == "changed_only":
        output_gdf = classified[
            classified["Change_Status"].isin(
                ["new_filtered_feature", "changed_geometry"]
            )
        ].copy()
    elif export_mode == "all_filtered":
        output_gdf = classified.copy()
    else:
        raise ValueError("export_mode must be 'changed_only' or 'all_filtered'.")

    if not add_status_fields:
        output_gdf = output_gdf.drop(
            columns=["Change_Status", "Match_Value", "Geometry_Diff"],
            errors="ignore",
        )

    final_layer = output_layer or existing_features_layer
    status_counts = classified["Change_Status"].value_counts().to_dict()
    changed_count = len(output_gdf)

    if output_gdf.empty:
        return (
            f"Filtered {len(filtered_updated)} updated feature(s); no features "
            f"needed export. Status counts: {status_counts}"
        )

    write_geopackage_layer(output_gdf, output_file, final_layer)
    return (
        f"Filtered {len(filtered_updated)} updated feature(s); exported "
        f"{changed_count} feature(s) to {output_file} layer {final_layer!r}. "
        f"Status counts: {status_counts}"
    )


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Filter updated polygons, match them to existing polygons by a stable "
            "attribute, and export new or geometry-changed features."
        )
    )
    parser.add_argument("--updated-features-file", required=True, help="Updated polygon file.")
    parser.add_argument("--updated-features-layer", default="", help="Layer name for updated polygons.")
    parser.add_argument("--existing-features-file", required=True, help="Existing GeoPackage or vector file.")
    parser.add_argument(
        "--existing-features-layer",
        default=EXISTING_FEATURES_LAYER,
        help=f"Existing layer name. Default: {EXISTING_FEATURES_LAYER}",
    )
    parser.add_argument("--output-file", required=True, help="Output GeoPackage.")
    parser.add_argument("--output-layer", default="", help="Output layer. Default: existing layer.")
    parser.add_argument(
        "--filter-field",
        default=FILTER_FIELD,
        help=f"Field used to filter updated features. Default: {FILTER_FIELD}",
    )
    parser.add_argument(
        "--filter-text",
        default=FILTER_TEXT,
        help=f"Text to search for in --filter-field. Default: {FILTER_TEXT}",
    )
    parser.add_argument(
        "--filter-regex",
        action="store_true",
        help="Treat --filter-text as a regular expression instead of plain text.",
    )
    parser.add_argument(
        "--filter-case-sensitive",
        action="store_true",
        help="Make the filter text search case-sensitive.",
    )
    parser.add_argument(
        "--match-field",
        default=MATCH_FIELD,
        help=f"Stable unique field used to match updated to existing features. Default: {MATCH_FIELD}",
    )
    parser.add_argument(
        "--match-case-sensitive",
        action="store_true",
        help="Make stable match values case-sensitive.",
    )
    parser.add_argument(
        "--export-mode",
        choices=["changed_only", "all_filtered"],
        default=EXPORT_MODE,
        help="Write only changed/new features, or all filtered updated features.",
    )
    parser.add_argument(
        "--no-status-fields",
        action="store_true",
        help="Do not add Change_Status, Match_Value, and Geometry_Diff fields.",
    )
    parser.add_argument(
        "--comparison-crs",
        default=COMPARISON_CRS,
        help="Projected CRS for geometry comparison. Default: updated CRS if projected, otherwise EPSG:3857.",
    )
    parser.add_argument(
        "--match-distance-tolerance",
        type=float,
        default=MATCH_DISTANCE_TOLERANCE,
        help="Geometry change tolerance in comparison CRS units.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    try:
        if argv:
            args = build_parser().parse_args(argv)
            message = export_changed_polygon_features(
                updated_features_file=args.updated_features_file,
                updated_features_layer=args.updated_features_layer or None,
                existing_features_file=args.existing_features_file,
                existing_features_layer=args.existing_features_layer,
                output_file=args.output_file,
                output_layer=args.output_layer or None,
                filter_field=args.filter_field,
                filter_text=args.filter_text,
                filter_uses_regex=args.filter_regex,
                filter_case_sensitive=args.filter_case_sensitive,
                match_field=args.match_field,
                match_case_sensitive=args.match_case_sensitive,
                export_mode=args.export_mode,
                add_status_fields=not args.no_status_fields,
                comparison_crs=args.comparison_crs or None,
                match_distance_tolerance=args.match_distance_tolerance,
            )
        else:
            if not UPDATED_FEATURES_FILE or not EXISTING_FEATURES_FILE or not OUTPUT_FILE:
                build_parser().print_help()
                print(
                    "\nNo command-line arguments were supplied. To run from an IDE, "
                    "fill in UPDATED_FEATURES_FILE, EXISTING_FEATURES_FILE, and "
                    "OUTPUT_FILE."
                )
                return 2

            message = export_changed_polygon_features(
                updated_features_file=UPDATED_FEATURES_FILE,
                updated_features_layer=UPDATED_FEATURES_LAYER or None,
                existing_features_file=EXISTING_FEATURES_FILE,
                existing_features_layer=EXISTING_FEATURES_LAYER,
                output_file=OUTPUT_FILE,
                output_layer=OUTPUT_LAYER or None,
                filter_field=FILTER_FIELD,
                filter_text=FILTER_TEXT,
                filter_uses_regex=FILTER_USES_REGEX,
                filter_case_sensitive=FILTER_CASE_SENSITIVE,
                match_field=MATCH_FIELD,
                match_case_sensitive=MATCH_CASE_SENSITIVE,
                export_mode=EXPORT_MODE,
                add_status_fields=ADD_STATUS_FIELDS,
                comparison_crs=COMPARISON_CRS or None,
                match_distance_tolerance=MATCH_DISTANCE_TOLERANCE,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
