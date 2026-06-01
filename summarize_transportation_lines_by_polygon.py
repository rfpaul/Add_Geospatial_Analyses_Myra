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

"""Summarize transportation line lengths inside polygon layers.

The defaults match the Illinois Nature Preserves project:

* NP_Sites is the main polygon layer.
* NPs_250ft_Buffer is copied back to NP_Sites with the "adj_" prefix.
* NPs_0pt5mi_Buffer is copied back to NP_Sites with the "sur_" prefix.

The summary-zone labels and distance descriptions are editable variables and
CLI arguments. The distance values are labels here because this script measures
against polygon layers that already exist; the actual buffer distances are set
when those polygons are created.
"""

#%% Package imports

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import geopandas as gpd
import pandas as pd
from pyproj import CRS
from shapely.geometry import box


#%% Editable settings for IDE users

PRIMARY_LINES_FILE = ""
PRIMARY_LINES_LAYER = ""
POLYGON_FILE = ""
OUTPUT_FILE = ""

SITE_LAYER = "NP_Sites"
ID_FIELD = "INPC_NUMBE"

# Each tuple is:
#   (polygon_layer_name, prefix_for_fields_added_to_site_layer, readable_label, distance_label)
#
# The readable label and distance label are printed in progress messages and
# make the purpose of each zone explicit. The prefix controls the field names
# added back to the main site layer.
SUMMARY_ZONES = [
    ("NPs_250ft_Buffer", "adj_", "adjacent buffer", "250 ft"),
    ("NPs_0pt5mi_Buffer", "sur_", "surrounding buffer", "0.5 mi"),
]

# Primary line fields. For IDOT roads, FC_TYPE is a text class and FC is a
# numeric fallback where values below 5 are treated as arterial.
CLASS_TEXT_FIELD = "FC_TYPE"
CLASS_CODE_FIELD = "FC"
TRAFFIC_FIELD = "AADT"
ARTERIAL_THRESHOLD = 5.0

# Optional secondary line dataset. For the Nature Preserves project this was
# used for railroads, reported in the Sum_RRs_ft field.
SECONDARY_LINES_FILE = ""
SECONDARY_LINES_LAYER = ""
SECONDARY_LENGTH_FIELD = "Sum_RRs_ft"


#%% Shared configuration and data structures

PRIMARY_METRIC_FIELDS: Dict[str, str] = {
    "non_arterial_road_length_ft": "int",
    "arterial_road_length_ft": "int",
    "total_road_length_ft": "int",
    "sum_weighted_AADT": "float",
    "mean_AADT": "float",
}


def metric_fields(secondary_length_field: str) -> Dict[str, str]:
    """Return the complete metric field mapping for output cleanup."""

    fields = dict(PRIMARY_METRIC_FIELDS)
    fields[secondary_length_field] = "int"
    return fields


@dataclass(frozen=True)
class SummaryZone:
    """A polygon layer whose line metrics should also be copied to sites."""

    layer_name: str
    prefix: str
    label: str
    distance_label: str


#%% General helpers

def parse_summary_zone(text: str) -> SummaryZone:
    """Parse a zone in the form LAYER:PREFIX:LABEL:DISTANCE_LABEL."""

    parts = [part.strip() for part in text.split(":", 3)]
    if len(parts) != 4 or not parts[0]:
        raise argparse.ArgumentTypeError(
            "Summary zones must look like "
            "'NPs_250ft_Buffer:adj_:adjacent buffer:250 ft'."
        )
    return SummaryZone(
        layer_name=parts[0],
        prefix=parts[1],
        label=parts[2],
        distance_label=parts[3],
    )


def summary_zones_from_tuples(values: Sequence[Tuple[str, str, str, str]]) -> List[SummaryZone]:
    """Convert editable IDE tuples to SummaryZone objects."""

    return [
        SummaryZone(
            layer_name=str(layer),
            prefix=str(prefix),
            label=str(label),
            distance_label=str(distance_label),
        )
        for layer, prefix, label, distance_label in values
    ]


def read_vector(path: str, layer: Optional[str] = None) -> gpd.GeoDataFrame:
    """Read a vector file; pass a layer name for GeoPackage inputs."""

    if layer:
        return gpd.read_file(path, layer=layer)
    return gpd.read_file(path)


def ensure_crs(gdf: gpd.GeoDataFrame, target_crs) -> gpd.GeoDataFrame:
    """Reproject a GeoDataFrame to target_crs when needed."""

    if gdf.crs is None:
        raise RuntimeError("Input dataset has no CRS defined.")
    if CRS.from_user_input(gdf.crs) != CRS.from_user_input(target_crs):
        return gdf.to_crs(target_crs)
    return gdf


def feet_factor_from_crs(crs) -> float:
    """Return the multiplier that converts CRS length units to feet."""

    axis_info = CRS.from_user_input(crs).axis_info
    if not axis_info:
        raise RuntimeError("CRS has no axis information; cannot determine units.")

    units = axis_info[0].unit_name.lower()
    if "foot" in units or "feet" in units:
        return 1.0
    if "metre" in units or "meter" in units:
        return 3.28084

    raise RuntimeError(f"Unsupported CRS units for feet conversion: {units}")


def empty_metrics_for_ids(
    ids: pd.Series,
    id_field: str,
    secondary_length_field: str,
) -> pd.DataFrame:
    """Create a metrics table filled with zeros for the supplied IDs."""

    out = pd.DataFrame({id_field: ids.dropna().unique()})
    for field, field_type in metric_fields(secondary_length_field).items():
        out[field] = 0 if field_type == "int" else 0.0
    return out


def merge_metrics_no_collision(
    base: gpd.GeoDataFrame,
    stats: pd.DataFrame,
    on: str,
) -> gpd.GeoDataFrame:
    """Merge stats while replacing old metric columns instead of creating suffixes."""

    if stats is None or stats.empty:
        return base

    overlap = [column for column in stats.columns if column != on and column in base.columns]
    if overlap:
        base = base.drop(columns=overlap)

    return base.merge(stats, on=on, how="left")


def write_geopackage_layer(
    gdf: gpd.GeoDataFrame,
    output_file: str,
    layer_name: str,
    geometry_name: str = "SHAPE",
    fid_name: str = "OBJECTID",
) -> None:
    """Write one GeoPackage layer with ESRI-friendly geometry and FID names."""

    output_gdf = gdf.rename_geometry(geometry_name)
    output_gdf.to_file(
        output_file,
        layer=layer_name,
        driver="GPKG",
        GEOMETRY_NAME=geometry_name,
        FID=fid_name,
    )


#%% Line measurement functions

def classify_primary_lines(
    df: pd.DataFrame,
    class_text_field: str,
    class_code_field: str,
    arterial_threshold: float,
) -> pd.Series:
    """Classify lines as arterial or non-arterial using text first, then codes."""

    if class_text_field in df.columns:
        values = df[class_text_field].astype(str)
        return values.apply(
            lambda value: "Arterial Road"
            if value.strip().lower().startswith("arterial")
            else "Non-Arterial Road"
        )

    if class_code_field in df.columns:
        codes = pd.to_numeric(df[class_code_field], errors="coerce")
        return codes.apply(
            lambda value: "Arterial Road"
            if pd.notna(value) and float(value) < arterial_threshold
            else "Non-Arterial Road"
        )

    return pd.Series("Non-Arterial Road", index=df.index)


def overlay_lines_with_polygons(
    lines: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    id_field: str,
) -> gpd.GeoDataFrame:
    """Clip lines to polygons and attach the polygon ID to each clipped segment."""

    if polygons.empty:
        return gpd.GeoDataFrame(
            {id_field: [], "geometry": []},
            geometry="geometry",
            crs=polygons.crs,
        )

    minx, miny, maxx, maxy = polygons.total_bounds
    bbox = gpd.GeoDataFrame(geometry=[box(minx, miny, maxx, maxy)], crs=polygons.crs)
    candidates = gpd.overlay(lines, bbox, how="intersection", keep_geom_type=True)

    if candidates.empty:
        return gpd.GeoDataFrame(
            {id_field: [], "geometry": []},
            geometry="geometry",
            crs=polygons.crs,
        )

    polygon_subset = polygons[[id_field, polygons.geometry.name]].rename(
        columns={id_field: "_polygon_id"}
    )

    intersections = gpd.overlay(
        candidates,
        polygon_subset,
        how="intersection",
        keep_geom_type=True,
    )

    if intersections.empty:
        return gpd.GeoDataFrame(
            {id_field: [], "geometry": []},
            geometry="geometry",
            crs=polygons.crs,
        )

    intersections[id_field] = intersections["_polygon_id"]
    intersections = intersections.drop(columns=["_polygon_id"])
    return intersections


def measure_primary_lines_for_polygons(
    primary_lines: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    id_field: str,
    feet_factor: float,
    class_text_field: str,
    class_code_field: str,
    traffic_field: str,
    arterial_threshold: float,
    secondary_length_field: str,
) -> pd.DataFrame:
    """Measure road-like line classes and traffic-weighted length by polygon."""

    intersections = overlay_lines_with_polygons(primary_lines, polygons, id_field)
    if intersections.empty:
        return empty_metrics_for_ids(polygons[id_field], id_field, secondary_length_field)

    intersections["_line_class"] = classify_primary_lines(
        intersections,
        class_text_field=class_text_field,
        class_code_field=class_code_field,
        arterial_threshold=arterial_threshold,
    )
    intersections["_length_ft"] = intersections.geometry.length * feet_factor

    if traffic_field in intersections.columns:
        traffic = pd.to_numeric(intersections[traffic_field], errors="coerce").fillna(0.0)
    else:
        traffic = pd.Series(0.0, index=intersections.index)

    intersections["_weighted_traffic"] = intersections["_length_ft"] * traffic

    non_arterial = (
        intersections[intersections["_line_class"] == "Non-Arterial Road"]
        .groupby(id_field)["_length_ft"]
        .sum()
        .rename("non_arterial_road_length_ft")
    )
    arterial = (
        intersections[intersections["_line_class"] == "Arterial Road"]
        .groupby(id_field)["_length_ft"]
        .sum()
        .rename("arterial_road_length_ft")
    )
    total = intersections.groupby(id_field)["_length_ft"].sum().rename("total_road_length_ft")
    weighted = (
        intersections.groupby(id_field)["_weighted_traffic"]
        .sum()
        .rename("sum_weighted_AADT")
    )

    out = pd.concat([non_arterial, arterial, total, weighted], axis=1).reset_index()
    for field in ["non_arterial_road_length_ft", "arterial_road_length_ft"]:
        if field not in out.columns:
            out[field] = 0.0

    out["mean_AADT"] = out.apply(
        lambda row: row["sum_weighted_AADT"] / row["total_road_length_ft"]
        if row["total_road_length_ft"] > 0
        else 0.0,
        axis=1,
    ).round(2)

    for field in [
        "non_arterial_road_length_ft",
        "arterial_road_length_ft",
        "total_road_length_ft",
    ]:
        out[field] = out[field].round(0).astype("Int64")

    return out


def measure_secondary_lines_for_polygons(
    secondary_lines: Optional[gpd.GeoDataFrame],
    polygons: gpd.GeoDataFrame,
    id_field: str,
    feet_factor: float,
    secondary_length_field: str,
) -> pd.DataFrame:
    """Measure total length for an optional second line dataset, such as rail."""

    out = pd.DataFrame({id_field: polygons[id_field].dropna().unique()})
    out[secondary_length_field] = 0
    out[secondary_length_field] = out[secondary_length_field].astype("Int64")

    if secondary_lines is None or secondary_lines.empty or polygons.empty:
        return out

    intersections = overlay_lines_with_polygons(secondary_lines, polygons, id_field)
    if intersections.empty:
        return out

    intersections["_length_ft"] = intersections.geometry.length * feet_factor
    stats = (
        intersections.groupby(id_field)["_length_ft"]
        .sum()
        .round(0)
        .astype("Int64")
        .rename(secondary_length_field)
        .reset_index()
    )

    out = out.drop(columns=[secondary_length_field]).merge(stats, on=id_field, how="left")
    out[secondary_length_field] = out[secondary_length_field].fillna(0).astype("Int64")
    return out


def combined_metrics_for_polygons(
    polygons: gpd.GeoDataFrame,
    primary_lines: gpd.GeoDataFrame,
    secondary_lines: Optional[gpd.GeoDataFrame],
    id_field: str,
    feet_factor: float,
    class_text_field: str,
    class_code_field: str,
    traffic_field: str,
    arterial_threshold: float,
    secondary_length_field: str,
) -> pd.DataFrame:
    """Measure primary and secondary lines, then combine the results."""

    primary_stats = measure_primary_lines_for_polygons(
        primary_lines=primary_lines,
        polygons=polygons,
        id_field=id_field,
        feet_factor=feet_factor,
        class_text_field=class_text_field,
        class_code_field=class_code_field,
        traffic_field=traffic_field,
        arterial_threshold=arterial_threshold,
        secondary_length_field=secondary_length_field,
    )
    secondary_stats = measure_secondary_lines_for_polygons(
        secondary_lines=secondary_lines,
        polygons=polygons,
        id_field=id_field,
        feet_factor=feet_factor,
        secondary_length_field=secondary_length_field,
    )

    stats = primary_stats.merge(secondary_stats, on=id_field, how="left")
    stats[secondary_length_field] = stats[secondary_length_field].fillna(0).astype("Int64")
    return stats


def attach_metrics_to_polygons(
    polygons: gpd.GeoDataFrame,
    stats: pd.DataFrame,
    id_field: str,
    secondary_length_field: str,
) -> gpd.GeoDataFrame:
    """Attach metrics to a polygon layer and fill empty values with zero."""

    out = merge_metrics_no_collision(polygons, stats, on=id_field)
    for field, field_type in metric_fields(secondary_length_field).items():
        if field not in out.columns:
            continue
        if field_type == "int":
            out[field] = out[field].fillna(0).astype("Int64")
        else:
            out[field] = out[field].fillna(0.0).astype(float)
    return out


def prefixed_metrics_for_sites(
    zone_stats: pd.DataFrame,
    zone: SummaryZone,
    id_field: str,
    secondary_length_field: str,
) -> pd.DataFrame:
    """Rename zone metrics so they can be joined back onto the site layer."""

    fields = metric_fields(secondary_length_field)
    df = zone_stats[[column for column in zone_stats.columns if column == id_field or column in fields]].copy()

    for field in fields:
        if field not in df.columns:
            df[field] = 0

    ordered_columns = [id_field] + list(fields.keys())
    rename_map = {field: f"{zone.prefix}{field}" for field in fields}
    return df[ordered_columns].rename(columns=rename_map)


#%% Main workflow

def summarize_transportation_lines_by_polygon(
    primary_lines_file: str,
    polygon_file: str,
    site_layer: str = SITE_LAYER,
    primary_lines_layer: Optional[str] = None,
    summary_zones: Sequence[SummaryZone] = (),
    secondary_lines_file: Optional[str] = None,
    secondary_lines_layer: Optional[str] = None,
    output_file: Optional[str] = None,
    id_field: str = ID_FIELD,
    class_text_field: str = CLASS_TEXT_FIELD,
    class_code_field: str = CLASS_CODE_FIELD,
    traffic_field: str = TRAFFIC_FIELD,
    arterial_threshold: float = ARTERIAL_THRESHOLD,
    secondary_length_field: str = SECONDARY_LENGTH_FIELD,
) -> str:
    """Measure lines in the site layer and optional summary-zone layers."""

    print("Reading line and polygon data...")
    primary_lines = read_vector(primary_lines_file, primary_lines_layer)
    sites = gpd.read_file(polygon_file, layer=site_layer)

    if id_field not in sites.columns:
        raise KeyError(f"ID field {id_field!r} was not found in the site layer.")
    if sites.crs is None:
        raise RuntimeError("Site layer has no CRS defined.")

    primary_lines = ensure_crs(primary_lines, sites.crs)
    secondary_lines = None
    if secondary_lines_file:
        secondary_lines = ensure_crs(
            read_vector(secondary_lines_file, secondary_lines_layer),
            sites.crs,
        )

    feet_factor = feet_factor_from_crs(sites.crs)
    output_file = output_file or polygon_file

    print(f"Measuring line lengths inside {site_layer!r}...")
    site_stats = combined_metrics_for_polygons(
        polygons=sites,
        primary_lines=primary_lines,
        secondary_lines=secondary_lines,
        id_field=id_field,
        feet_factor=feet_factor,
        class_text_field=class_text_field,
        class_code_field=class_code_field,
        traffic_field=traffic_field,
        arterial_threshold=arterial_threshold,
        secondary_length_field=secondary_length_field,
    )
    sites_with_metrics = attach_metrics_to_polygons(
        polygons=sites,
        stats=site_stats,
        id_field=id_field,
        secondary_length_field=secondary_length_field,
    )

    zone_outputs: List[Tuple[str, gpd.GeoDataFrame, pd.DataFrame, SummaryZone]] = []
    for zone in summary_zones:
        print(
            f"Measuring line lengths inside {zone.layer_name!r} "
            f"({zone.label}, {zone.distance_label})..."
        )
        zone_polygons = gpd.read_file(polygon_file, layer=zone.layer_name)
        if id_field not in zone_polygons.columns:
            raise KeyError(f"ID field {id_field!r} was not found in {zone.layer_name!r}.")
        zone_polygons = ensure_crs(zone_polygons, sites.crs)

        zone_stats = combined_metrics_for_polygons(
            polygons=zone_polygons,
            primary_lines=primary_lines,
            secondary_lines=secondary_lines,
            id_field=id_field,
            feet_factor=feet_factor,
            class_text_field=class_text_field,
            class_code_field=class_code_field,
            traffic_field=traffic_field,
            arterial_threshold=arterial_threshold,
            secondary_length_field=secondary_length_field,
        )
        zone_with_metrics = attach_metrics_to_polygons(
            polygons=zone_polygons,
            stats=zone_stats,
            id_field=id_field,
            secondary_length_field=secondary_length_field,
        )
        zone_outputs.append((zone.layer_name, zone_with_metrics, zone_stats, zone))

        prefixed_stats = prefixed_metrics_for_sites(
            zone_stats=zone_stats,
            zone=zone,
            id_field=id_field,
            secondary_length_field=secondary_length_field,
        )
        sites_with_metrics = merge_metrics_no_collision(
            sites_with_metrics,
            prefixed_stats,
            on=id_field,
        )

    # Fill any prefixed zone metrics left blank on the main site layer.
    for zone in summary_zones:
        for field, field_type in metric_fields(secondary_length_field).items():
            column = f"{zone.prefix}{field}"
            if column not in sites_with_metrics.columns:
                continue
            if field_type == "int":
                sites_with_metrics[column] = sites_with_metrics[column].fillna(0).astype("Int64")
            else:
                sites_with_metrics[column] = sites_with_metrics[column].fillna(0.0).astype(float)

    print(f"Writing site metrics to {output_file!r}...")
    write_geopackage_layer(sites_with_metrics, output_file, site_layer)

    for layer_name, zone_with_metrics, _, _ in zone_outputs:
        print(f"Writing zone metrics to layer {layer_name!r}...")
        write_geopackage_layer(zone_with_metrics, output_file, layer_name)

    return f"Metrics written to {output_file}"


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Summarize road/rail line lengths by site polygons and configurable "
            "summary-zone polygon layers."
        )
    )
    parser.add_argument("--primary-lines-file", required=True, help="Road or primary line dataset.")
    parser.add_argument("--primary-lines-layer", default="", help="Layer name for primary lines.")
    parser.add_argument("--polygon-file", required=True, help="GeoPackage containing site and zone layers.")
    parser.add_argument("--site-layer", default=SITE_LAYER, help=f"Site layer name. Default: {SITE_LAYER}")
    parser.add_argument("--output-file", default="", help="Output GeoPackage. Default: overwrite polygon file.")
    parser.add_argument("--id-field", default=ID_FIELD, help=f"Unique polygon ID field. Default: {ID_FIELD}")
    parser.add_argument("--class-text-field", default=CLASS_TEXT_FIELD, help="Text field for line class.")
    parser.add_argument("--class-code-field", default=CLASS_CODE_FIELD, help="Numeric fallback class field.")
    parser.add_argument("--traffic-field", default=TRAFFIC_FIELD, help="Traffic/AADT field.")
    parser.add_argument(
        "--arterial-threshold",
        type=float,
        default=ARTERIAL_THRESHOLD,
        help="Numeric class values below this are arterial when text class is absent.",
    )
    parser.add_argument("--secondary-lines-file", default="", help="Optional secondary line dataset, such as rails.")
    parser.add_argument("--secondary-lines-layer", default="", help="Layer name for secondary lines.")
    parser.add_argument(
        "--secondary-length-field",
        default=SECONDARY_LENGTH_FIELD,
        help=f"Output field for secondary-line length. Default: {SECONDARY_LENGTH_FIELD}",
    )
    parser.add_argument(
        "--summary-zone",
        action="append",
        type=parse_summary_zone,
        default=[],
        metavar="LAYER:PREFIX:LABEL:DISTANCE",
        help=(
            "Polygon layer metrics to copy back to sites. May be repeated. "
            "Example: 'NPs_250ft_Buffer:adj_:adjacent buffer:250 ft'."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    if argv:
        args = build_parser().parse_args(argv)
        primary_lines_file = args.primary_lines_file
        primary_lines_layer = args.primary_lines_layer or None
        polygon_file = args.polygon_file
        site_layer = args.site_layer
        output_file = args.output_file or None
        id_field = args.id_field
        class_text_field = args.class_text_field
        class_code_field = args.class_code_field
        traffic_field = args.traffic_field
        arterial_threshold = args.arterial_threshold
        secondary_lines_file = args.secondary_lines_file or None
        secondary_lines_layer = args.secondary_lines_layer or None
        secondary_length_field = args.secondary_length_field
        summary_zones = args.summary_zone or summary_zones_from_tuples(SUMMARY_ZONES)
    else:
        if not PRIMARY_LINES_FILE or not POLYGON_FILE:
            build_parser().print_help()
            print(
                "\nNo command-line arguments were supplied. To run from an IDE, "
                "fill in PRIMARY_LINES_FILE and POLYGON_FILE in the editable "
                "settings cell."
            )
            return 2

        primary_lines_file = PRIMARY_LINES_FILE
        primary_lines_layer = PRIMARY_LINES_LAYER or None
        polygon_file = POLYGON_FILE
        site_layer = SITE_LAYER
        output_file = OUTPUT_FILE or None
        id_field = ID_FIELD
        class_text_field = CLASS_TEXT_FIELD
        class_code_field = CLASS_CODE_FIELD
        traffic_field = TRAFFIC_FIELD
        arterial_threshold = ARTERIAL_THRESHOLD
        secondary_lines_file = SECONDARY_LINES_FILE or None
        secondary_lines_layer = SECONDARY_LINES_LAYER or None
        secondary_length_field = SECONDARY_LENGTH_FIELD
        summary_zones = summary_zones_from_tuples(SUMMARY_ZONES)

    message = summarize_transportation_lines_by_polygon(
        primary_lines_file=primary_lines_file,
        primary_lines_layer=primary_lines_layer,
        polygon_file=polygon_file,
        site_layer=site_layer,
        summary_zones=summary_zones,
        secondary_lines_file=secondary_lines_file,
        secondary_lines_layer=secondary_lines_layer,
        output_file=output_file,
        id_field=id_field,
        class_text_field=class_text_field,
        class_code_field=class_code_field,
        traffic_field=traffic_field,
        arterial_threshold=arterial_threshold,
        secondary_length_field=secondary_length_field,
    )
    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
