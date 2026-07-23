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

"""Merge changed/new polygon features into an existing polygon layer.

The usual workflow is:

1. Run export_changed_polygon_features.py to create a layer of updated records
   that are either new or have changed geometry.
2. Run this script to drop replaced records from the existing layer and append
   the changed/new records.

The script does not assign or modify IDs. It uses a stable match field such as
MANAGED__1 or SHAPE_ID to decide which existing records should be replaced.
"""

#%% Package imports

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import geopandas as gpd
import pandas as pd
import pyogrio


#%% Editable settings for IDE users

EXISTING_FEATURES_FILE = ""
EXISTING_FEATURES_LAYER = "NPs_Flagged_for_SVAs"
CHANGED_FEATURES_FILE = ""
CHANGED_FEATURES_LAYER = "NPs_Flagged_for_SVAs"
OUTPUT_FILE = "merged_polygon_features.gpkg"
OUTPUT_LAYER = ""

# Stable attribute used to identify the same feature across old and updated
# datasets. For the Nature Preserves workflow, MANAGED__1 or SHAPE_ID are good
# candidates.
MATCH_FIELD = "MANAGED__1"
MATCH_CASE_SENSITIVE = False

# If the changed/new layer has a Change_Status field from
# export_changed_polygon_features.py, keep only these statuses before merging.
# If the field is absent, all changed/new records are used.
STATUS_FIELD = "Change_Status"
STATUS_VALUES_TO_MERGE = ["changed_geometry", "new_filtered_feature"]

# By default, remove review/status fields from the final merged inventory.
DROP_STATUS_FIELDS = True
STATUS_FIELDS_TO_DROP = ["Change_Status", "Match_Value", "Geometry_Diff"]

# Column handling:
#   union    = keep all fields from existing and changed/new layers
#   existing = keep only fields already present in the existing layer
#   changed  = keep only fields present in the changed/new layer
COLUMN_MODE = "union"


#%% Function definitions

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
    """Normalize a match value for reliable comparisons."""

    text = clean_text(value)
    return text if case_sensitive else text.upper()


def split_csv(value: str) -> List[str]:
    """Return a clean list from a comma-separated command-line value."""

    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def read_vector(path: str, layer: Optional[str] = None) -> gpd.GeoDataFrame:
    """Read a vector file, optionally using a named layer."""

    if layer:
        return gpd.read_file(path, layer=layer)
    return gpd.read_file(path)


def normalize_geometry_column(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Use a predictable active geometry column name while processing."""

    if gdf.geometry.name != "geometry":
        return gdf.rename_geometry("geometry")
    return gdf.copy()


def normalized_match_series(
    gdf: gpd.GeoDataFrame,
    match_field: str,
    case_sensitive: bool,
) -> pd.Series:
    """Return normalized match values for a GeoDataFrame."""

    return gdf[match_field].apply(
        lambda value: normalize_match_value(value, case_sensitive=case_sensitive)
    )


def duplicate_nonblank_values(
    gdf: gpd.GeoDataFrame,
    match_field: str,
    case_sensitive: bool,
) -> List[str]:
    """Return duplicate nonblank match values."""

    values = normalized_match_series(gdf, match_field, case_sensitive)
    values = values[values != ""]
    counts = values.value_counts()
    return counts[counts > 1].index.tolist()


def require_merge_inputs(
    existing_features: gpd.GeoDataFrame,
    changed_features: gpd.GeoDataFrame,
    match_field: str,
    case_sensitive: bool,
) -> None:
    """Validate CRS, required fields, and stable-key uniqueness."""

    if existing_features.empty:
        raise ValueError("Existing features layer has no features.")
    if changed_features.empty:
        raise ValueError("Changed/new features layer has no features.")
    if existing_features.crs is None:
        raise ValueError("Existing features layer has no CRS.")
    if changed_features.crs is None:
        raise ValueError("Changed/new features layer has no CRS.")

    for label, gdf in [
        ("existing features", existing_features),
        ("changed/new features", changed_features),
    ]:
        if match_field not in gdf.columns:
            raise KeyError(f"Match field {match_field!r} was not found in {label}.")

        duplicates = duplicate_nonblank_values(
            gdf,
            match_field=match_field,
            case_sensitive=case_sensitive,
        )
        if duplicates:
            preview = ", ".join(duplicates[:5])
            raise ValueError(
                f"Match field {match_field!r} must be unique in {label}. "
                f"Duplicate value(s): {preview}"
            )


def filter_changed_features_by_status(
    changed_features: gpd.GeoDataFrame,
    status_field: str,
    status_values_to_merge: Sequence[str],
) -> gpd.GeoDataFrame:
    """Use status values from the change-export script when available."""

    if not status_field or status_field not in changed_features.columns:
        return changed_features.copy()
    if not status_values_to_merge:
        return changed_features.copy()

    allowed = {value.lower() for value in status_values_to_merge}
    status = changed_features[status_field].astype("string").str.lower()
    return changed_features[status.isin(allowed)].copy()


def columns_for_mode(
    existing_features: gpd.GeoDataFrame,
    changed_features: gpd.GeoDataFrame,
    column_mode: str,
) -> List[str]:
    """Choose output columns for the requested column mode."""

    existing_columns = [column for column in existing_features.columns if column != "geometry"]
    changed_columns = [column for column in changed_features.columns if column != "geometry"]

    if column_mode == "existing":
        columns = existing_columns
    elif column_mode == "changed":
        columns = changed_columns
    elif column_mode == "union":
        columns = existing_columns + [
            column for column in changed_columns if column not in existing_columns
        ]
    else:
        raise ValueError("column_mode must be 'union', 'existing', or 'changed'.")

    return columns + ["geometry"]


def align_columns(
    gdf: gpd.GeoDataFrame,
    columns: Sequence[str],
    crs,
) -> gpd.GeoDataFrame:
    """Return a GeoDataFrame with exactly the requested columns."""

    aligned = gdf.reindex(columns=columns)
    return gpd.GeoDataFrame(aligned, geometry="geometry", crs=crs)


def write_geopackage_layer(
    gdf: gpd.GeoDataFrame,
    output_file: str,
    layer_name: str,
    geometry_name: str = "SHAPE",
    fid_name: str = "OBJECTID",
    overwrite: bool = True,
) -> None:
    """Write one GeoPackage layer using the project's ESRI-friendly names."""

    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    output_gdf = gdf.rename_geometry(geometry_name)
    if overwrite:
        try:
            pyogrio.remove_layer(path, layer_name)
        except Exception:
            pass

    output_gdf.to_file(
        path,
        driver="GPKG",
        layer=layer_name,
        GEOMETRY_NAME=geometry_name,
        FID=fid_name,
    )


def merge_changed_polygon_features(
    existing_features_file: str,
    changed_features_file: str,
    output_file: str = OUTPUT_FILE,
    existing_features_layer: Optional[str] = EXISTING_FEATURES_LAYER,
    changed_features_layer: Optional[str] = CHANGED_FEATURES_LAYER,
    output_layer: Optional[str] = None,
    match_field: str = MATCH_FIELD,
    match_case_sensitive: bool = MATCH_CASE_SENSITIVE,
    status_field: str = STATUS_FIELD,
    status_values_to_merge: Optional[Iterable[str]] = None,
    drop_status_fields: bool = DROP_STATUS_FIELDS,
    status_fields_to_drop: Optional[Iterable[str]] = None,
    column_mode: str = COLUMN_MODE,
) -> str:
    """Drop replaced existing features and append changed/new features."""

    status_values_to_merge = list(status_values_to_merge or STATUS_VALUES_TO_MERGE)
    status_fields_to_drop = list(status_fields_to_drop or STATUS_FIELDS_TO_DROP)

    existing_features = normalize_geometry_column(
        read_vector(existing_features_file, existing_features_layer)
    )
    changed_features = normalize_geometry_column(
        read_vector(changed_features_file, changed_features_layer)
    )

    require_merge_inputs(
        existing_features=existing_features,
        changed_features=changed_features,
        match_field=match_field,
        case_sensitive=match_case_sensitive,
    )

    if changed_features.crs != existing_features.crs:
        changed_features = changed_features.to_crs(existing_features.crs)

    changed_to_merge = filter_changed_features_by_status(
        changed_features=changed_features,
        status_field=status_field,
        status_values_to_merge=status_values_to_merge,
    )
    if changed_to_merge.empty:
        raise ValueError("No changed/new features remain after status filtering.")

    replacement_values = normalized_match_series(
        changed_to_merge,
        match_field=match_field,
        case_sensitive=match_case_sensitive,
    )
    replacement_values = set(replacement_values[replacement_values != ""])

    existing_values = normalized_match_series(
        existing_features,
        match_field=match_field,
        case_sensitive=match_case_sensitive,
    )
    keep_existing = existing_features[~existing_values.isin(replacement_values)].copy()

    if drop_status_fields:
        changed_to_merge = changed_to_merge.drop(
            columns=[field for field in status_fields_to_drop if field in changed_to_merge.columns],
            errors="ignore",
        )
        keep_existing = keep_existing.drop(
            columns=[field for field in status_fields_to_drop if field in keep_existing.columns],
            errors="ignore",
        )

    output_columns = columns_for_mode(
        existing_features=keep_existing,
        changed_features=changed_to_merge,
        column_mode=column_mode,
    )
    keep_existing = align_columns(keep_existing, output_columns, existing_features.crs)
    changed_to_merge = align_columns(changed_to_merge, output_columns, existing_features.crs)

    merged = pd.concat([keep_existing, changed_to_merge], ignore_index=True)
    merged = gpd.GeoDataFrame(merged, geometry="geometry", crs=existing_features.crs)

    final_layer = output_layer or existing_features_layer or changed_features_layer
    if not final_layer:
        final_layer = "merged_polygon_features"

    write_geopackage_layer(merged, output_file, final_layer)

    replaced_count = len(existing_features) - len(keep_existing)
    appended_count = len(changed_to_merge)
    return (
        f"Merged layer written to {output_file} layer {final_layer!r}. "
        f"Dropped {replaced_count} replaced existing feature(s), appended "
        f"{appended_count} changed/new feature(s), final feature count: {len(merged)}."
    )


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Merge changed/new polygon features into an existing layer by "
            "dropping matching existing features and appending the changed/new records."
        )
    )
    parser.add_argument("--existing-features-file", required=True, help="Existing vector file.")
    parser.add_argument("--existing-features-layer", default=EXISTING_FEATURES_LAYER, help="Existing layer name.")
    parser.add_argument("--changed-features-file", required=True, help="Changed/new vector file.")
    parser.add_argument("--changed-features-layer", default=CHANGED_FEATURES_LAYER, help="Changed/new layer name.")
    parser.add_argument("--output-file", required=True, help="Output GeoPackage.")
    parser.add_argument("--output-layer", default="", help="Output layer. Default: existing layer.")
    parser.add_argument("--match-field", default=MATCH_FIELD, help=f"Stable unique match field. Default: {MATCH_FIELD}")
    parser.add_argument("--match-case-sensitive", action="store_true", help="Make match values case-sensitive.")
    parser.add_argument("--status-field", default=STATUS_FIELD, help=f"Status field to filter, if present. Default: {STATUS_FIELD}")
    parser.add_argument(
        "--status-values",
        default=",".join(STATUS_VALUES_TO_MERGE),
        help="Comma-separated status values to merge when --status-field exists.",
    )
    parser.add_argument(
        "--ignore-status-field",
        action="store_true",
        help="Merge all changed/new records even when a status field is present.",
    )
    parser.add_argument(
        "--keep-status-fields",
        action="store_true",
        help="Keep Change_Status, Match_Value, and Geometry_Diff in the merged output.",
    )
    parser.add_argument(
        "--column-mode",
        choices=["union", "existing", "changed"],
        default=COLUMN_MODE,
        help="How to choose output columns. Default: union.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    try:
        if argv:
            args = build_parser().parse_args(argv)
            status_values = [] if args.ignore_status_field else split_csv(args.status_values)
            message = merge_changed_polygon_features(
                existing_features_file=args.existing_features_file,
                existing_features_layer=args.existing_features_layer or None,
                changed_features_file=args.changed_features_file,
                changed_features_layer=args.changed_features_layer or None,
                output_file=args.output_file,
                output_layer=args.output_layer or None,
                match_field=args.match_field,
                match_case_sensitive=args.match_case_sensitive,
                status_field="" if args.ignore_status_field else args.status_field,
                status_values_to_merge=status_values,
                drop_status_fields=not args.keep_status_fields,
                column_mode=args.column_mode,
            )
        else:
            if not EXISTING_FEATURES_FILE or not CHANGED_FEATURES_FILE or not OUTPUT_FILE:
                build_parser().print_help()
                print(
                    "\nNo command-line arguments were supplied. To run from an IDE, "
                    "fill in EXISTING_FEATURES_FILE, CHANGED_FEATURES_FILE, and "
                    "OUTPUT_FILE."
                )
                return 2

            message = merge_changed_polygon_features(
                existing_features_file=EXISTING_FEATURES_FILE,
                existing_features_layer=EXISTING_FEATURES_LAYER or None,
                changed_features_file=CHANGED_FEATURES_FILE,
                changed_features_layer=CHANGED_FEATURES_LAYER or None,
                output_file=OUTPUT_FILE,
                output_layer=OUTPUT_LAYER or None,
                match_field=MATCH_FIELD,
                match_case_sensitive=MATCH_CASE_SENSITIVE,
                status_field=STATUS_FIELD,
                status_values_to_merge=STATUS_VALUES_TO_MERGE,
                drop_status_fields=DROP_STATUS_FIELDS,
                column_mode=COLUMN_MODE,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
