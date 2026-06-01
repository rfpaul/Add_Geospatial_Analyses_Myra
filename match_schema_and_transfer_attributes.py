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

"""Match a GeoDataFrame to an ESRI-style schema and transfer attributes."""

#%% Package imports

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import geopandas as gpd
import pandas as pd
import pyogrio


#%% Editable settings for IDE users

INPUT_GPKG = ""
INPUT_LAYER = ""
SCHEMA_JSON = ""
OUTPUT_GPKG = ""
OUTPUT_LAYER = ""

EXISTING_GPKG = ""
EXISTING_LAYER = ""
TRANSFER_COLUMNS: List[str] = []
DROP_COLUMNS: List[str] = []
JOIN_MODE = "fillna"  # "fillna" or "overwrite"
JOIN_KEY = "INPC_NUMBE"


#%% Schema settings

ESRI_TO_PANDAS_TYPES: Dict[str, str] = {
    "esriFieldTypeString": "string",
    "esriFieldTypeInteger": "Int64",
    "esriFieldTypeSmallInteger": "Int64",
    "esriFieldTypeSingle": "float64",
    "esriFieldTypeDouble": "float64",
    "esriFieldTypeDate": "datetime64[ns]",
    "esriFieldTypeGlobalID": "string",
    "esriFieldTypeGUID": "string",
    "esriFieldTypeOID": "Int64",
    "string": "string",
    "integer": "Int64",
    "float": "float64",
    "double": "float64",
    "date": "datetime64[ns]",
}

# Add project-specific overrides here when a field needs a type that differs
# from the schema JSON.
SCHEMA_OVERRIDES: Dict[str, str] = {}

CENTRAL_TZ = "America/Chicago"


#%% General helpers

def parse_text_list(value: str) -> List[str]:
    """Parse either a JSON list or a comma-separated list of strings."""

    if not value:
        return []

    value = value.strip()
    if value.startswith("["):
        parsed = json.loads(value)
        return [str(item) for item in parsed]

    return [part.strip() for part in value.split(",") if part.strip()]


def normalize_key(series: pd.Series) -> pd.Series:
    """Normalize join keys for more reliable string matching."""

    return series.astype("string").str.strip().str.upper()


#%% Schema helpers

def load_esri_schema(schema_json_path: str) -> Dict[str, str]:
    """Read an ESRI field schema JSON and return {field_name: pandas_dtype}."""

    with open(schema_json_path, "r", encoding="utf-8") as file_obj:
        schema_json = json.load(file_obj)

    if "fields" in schema_json:
        fields_iter = schema_json["fields"]
    elif isinstance(schema_json, dict):
        fields_iter = [{"name": key, "type": value} for key, value in schema_json.items()]
    else:
        raise ValueError("Schema JSON must have a 'fields' array or be a {name: type} mapping.")

    mapping: Dict[str, str] = {}
    for field in fields_iter:
        name = field.get("name")
        field_type = field.get("type") or field.get("fieldType")
        if not name or not field_type:
            continue
        mapping[name] = ESRI_TO_PANDAS_TYPES.get(field_type, "string")

    mapping.update(SCHEMA_OVERRIDES)
    return mapping


def coerce_series_dtype(series: pd.Series, target_dtype: str) -> pd.Series:
    """Coerce a pandas Series to the dtype requested by the schema."""

    if target_dtype == "datetime64[ns]":
        datetimes = pd.to_datetime(series, errors="coerce", utc=True)
        try:
            datetimes = datetimes.dt.tz_convert(CENTRAL_TZ)
        except Exception:
            datetimes = (
                pd.to_datetime(series, errors="coerce")
                .dt.tz_localize(CENTRAL_TZ, nonexistent="shift_forward", ambiguous="NaT")
            )
        return datetimes.dt.strftime("%Y-%m-%dT%H:%M:%S%z")

    if target_dtype == "string":
        return series.astype("string")
    if target_dtype == "Int64":
        return pd.to_numeric(series, errors="coerce").astype("Int64")
    if target_dtype in ("float64", "float32"):
        return pd.to_numeric(series, errors="coerce")

    try:
        return series.astype(target_dtype)
    except Exception:
        return series


def enforce_schema(
    gdf: gpd.GeoDataFrame,
    schema: Dict[str, str],
) -> Tuple[gpd.GeoDataFrame, Dict[str, str]]:
    """Add missing fields, coerce dtypes, and place schema fields in order."""

    gdf = gdf.copy()
    changes: Dict[str, str] = {}

    for field, dtype in schema.items():
        if field not in gdf.columns:
            gdf[field] = pd.Series([pd.NA] * len(gdf), dtype="string" if dtype == "string" else "object")
            changes[field] = "added"

    for field, dtype in schema.items():
        before = str(gdf[field].dtype)
        gdf[field] = coerce_series_dtype(gdf[field], dtype)
        after = str(gdf[field].dtype)
        if before != after:
            changes[field] = f"{before} -> {after}"

    geometry_column = gdf.geometry.name
    schema_columns = [field for field in schema if field in gdf.columns]
    remaining_columns = [
        column
        for column in gdf.columns
        if column not in schema_columns and column != geometry_column
    ]
    return gdf[[geometry_column] + schema_columns + remaining_columns], changes


#%% Attribute transfer helpers

def transfer_columns(
    target: gpd.GeoDataFrame,
    existing: pd.DataFrame,
    key: str,
    columns: Iterable[str],
    mode: str = "fillna",
) -> gpd.GeoDataFrame:
    """Transfer columns from existing to target using a normalized key field."""

    if key not in target.columns:
        raise KeyError(f"Key {key!r} not found in target data.")
    if key not in existing.columns:
        raise KeyError(f"Key {key!r} not found in existing data.")

    columns = list(columns)
    target_copy = target.copy()
    existing_copy = existing[[key] + [column for column in columns if column in existing.columns]].copy()

    target_copy[key] = normalize_key(target_copy[key])
    existing_copy[key] = normalize_key(existing_copy[key])
    existing_copy = existing_copy.sort_values(by=[key]).groupby(key, as_index=False).first()

    joined = target_copy.merge(existing_copy, on=key, how="left", suffixes=("", "_existing"))

    for column in columns:
        existing_column = f"{column}_existing"
        if column not in joined.columns:
            joined[column] = pd.NA
        if existing_column not in joined.columns:
            continue

        if mode == "overwrite":
            joined[column] = joined[existing_column].where(joined[existing_column].notna(), joined[column])
        else:
            joined[column] = joined[column].where(joined[column].notna(), joined[existing_column])
        joined = joined.drop(columns=[existing_column])

    return gpd.GeoDataFrame(joined, geometry=target.geometry.name, crs=target.crs)


#%% Input/output helpers

def read_layer(gpkg_path: str, layer: str) -> gpd.GeoDataFrame:
    """Read one GeoPackage layer."""

    return gpd.read_file(gpkg_path, layer=layer)


def write_layer_gpkg_shape_objectid(
    gdf: gpd.GeoDataFrame,
    output_gpkg: str,
    output_layer: str,
    overwrite: bool = True,
) -> None:
    """Write a GeoPackage layer with SHAPE geometry and OBJECTID FID names."""

    output_gdf = gdf.copy()
    if "OBJECTID" in output_gdf.columns:
        output_gdf = output_gdf.drop(columns=["OBJECTID"])

    if overwrite:
        try:
            pyogrio.remove_layer(output_gpkg, output_layer)
        except Exception:
            pass

    pyogrio.write_dataframe(
        output_gdf,
        output_gpkg,
        layer=output_layer,
        driver="GPKG",
        layer_options={
            "GEOMETRY_NAME": "SHAPE",
            "FID": "OBJECTID",
        },
    )


#%% Main workflow

def match_schema_and_transfer_attributes(
    input_gpkg: str,
    input_layer: str,
    schema_json: str,
    output_gpkg: str,
    output_layer: str,
    existing_gpkg: Optional[str] = None,
    existing_layer: Optional[str] = None,
    transfer_cols: Optional[Iterable[str]] = None,
    drop_cols: Optional[Iterable[str]] = None,
    join_mode: str = JOIN_MODE,
    join_key: str = JOIN_KEY,
) -> Tuple[gpd.GeoDataFrame, Dict[str, str]]:
    """Execute the schema-match and optional attribute-transfer workflow."""

    gdf = read_layer(input_gpkg, input_layer)
    schema = load_esri_schema(schema_json)
    gdf, changes = enforce_schema(gdf, schema)

    transfer_cols = list(transfer_cols or [])
    if existing_gpkg and existing_layer and transfer_cols:
        existing_df = read_layer(existing_gpkg, existing_layer)
        keep_columns = [join_key] + [column for column in transfer_cols if column in existing_df.columns]
        existing_df = pd.DataFrame(existing_df[keep_columns])
        gdf = transfer_columns(
            target=gdf,
            existing=existing_df,
            key=join_key,
            columns=transfer_cols,
            mode=join_mode,
        )

    # Public outputs should follow the supplied schema. Keep geometry, schema
    # fields, and nothing else unless the user later changes this behavior.
    geometry_column = gdf.geometry.name
    schema_columns = [field for field in schema if field in gdf.columns]
    gdf = gdf[[geometry_column] + schema_columns]

    if drop_cols:
        drop_list = [
            column
            for column in drop_cols
            if column in gdf.columns and column != geometry_column
        ]
        if drop_list:
            gdf = gdf.drop(columns=drop_list)

    write_layer_gpkg_shape_objectid(gdf, output_gpkg, output_layer, overwrite=True)
    return gdf, changes


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Match an ESRI schema, optionally transfer attributes, and write a GeoPackage."
    )
    parser.add_argument("--input-gpkg", required=True, help="Input GeoPackage.")
    parser.add_argument("--input-layer", required=True, help="Input layer name.")
    parser.add_argument("--schema-json", required=True, help="ESRI schema JSON path.")
    parser.add_argument("--output-gpkg", required=True, help="Output GeoPackage.")
    parser.add_argument("--output-layer", required=True, help="Output layer name.")
    parser.add_argument("--existing-gpkg", default="", help="Existing GeoPackage for attribute transfer.")
    parser.add_argument("--existing-layer", default="", help="Existing layer for attribute transfer.")
    parser.add_argument("--transfer-cols", default="", help="JSON or comma-separated columns to transfer.")
    parser.add_argument("--transfer-col", action="append", default=[], help="Column to transfer. May be repeated.")
    parser.add_argument("--drop-cols", default="", help="JSON or comma-separated columns to drop from output.")
    parser.add_argument("--drop-col", action="append", default=[], help="Column to drop. May be repeated.")
    parser.add_argument("--join-key", default=JOIN_KEY, help=f"Join key field. Default: {JOIN_KEY}")
    parser.add_argument("--join-mode", choices=["fillna", "overwrite"], default=JOIN_MODE, help="How to apply transferred values.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    try:
        if argv:
            args = build_parser().parse_args(argv)
            transfer_cols = args.transfer_col or parse_text_list(args.transfer_cols)
            drop_cols = args.drop_col or parse_text_list(args.drop_cols)
            _, changes = match_schema_and_transfer_attributes(
                input_gpkg=args.input_gpkg,
                input_layer=args.input_layer,
                schema_json=args.schema_json,
                output_gpkg=args.output_gpkg,
                output_layer=args.output_layer,
                existing_gpkg=args.existing_gpkg or None,
                existing_layer=args.existing_layer or None,
                transfer_cols=transfer_cols,
                drop_cols=drop_cols,
                join_mode=args.join_mode,
                join_key=args.join_key,
            )
        else:
            if not INPUT_GPKG or not INPUT_LAYER or not SCHEMA_JSON or not OUTPUT_GPKG or not OUTPUT_LAYER:
                build_parser().print_help()
                print(
                    "\nNo command-line arguments were supplied. To run from an IDE, "
                    "fill in INPUT_GPKG, INPUT_LAYER, SCHEMA_JSON, OUTPUT_GPKG, "
                    "and OUTPUT_LAYER."
                )
                return 2

            _, changes = match_schema_and_transfer_attributes(
                input_gpkg=INPUT_GPKG,
                input_layer=INPUT_LAYER,
                schema_json=SCHEMA_JSON,
                output_gpkg=OUTPUT_GPKG,
                output_layer=OUTPUT_LAYER,
                existing_gpkg=EXISTING_GPKG or None,
                existing_layer=EXISTING_LAYER or None,
                transfer_cols=TRANSFER_COLUMNS,
                drop_cols=DROP_COLUMNS,
                join_mode=JOIN_MODE,
                join_key=JOIN_KEY,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Schema match complete.")
    if changes:
        print("Fields added or coerced:")
        for field, change in changes.items():
            print(f"  - {field}: {change}")
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
