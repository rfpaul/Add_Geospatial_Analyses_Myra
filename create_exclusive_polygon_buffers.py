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

"""Create exclusive polygon buffer layers.

The script was written for the Illinois Nature Preserves workflow, but the
function names and command-line options are intentionally generic. The default
layer names and ID field still match the Nature Preserves project so the script
can be used on the np-sva branch without much editing.

Run from a shell:

    python create_exclusive_polygon_buffers.py \
        --input-file sites.gpkg \
        --input-layer NP_Sites \
        --output-file sites_with_buffers.gpkg

Run from an IDE:

    Edit the variables in the "Editable settings" cell, then press Run.
"""

#%% Package imports

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import geopandas as gpd
import pandas as pd
from shapely.ops import unary_union


#%% Editable settings for IDE users
#
# Leave these paths blank if you normally run from the command line. When this
# file is run without command-line arguments, the script uses the values below.

INPUT_FILE = ""
INPUT_LAYER = "NP_Sites"
OUTPUT_FILE = ""

# Field that uniquely identifies each source polygon. For the Nature Preserves
# project this is the INPC number, but any unique text or numeric field works.
ID_FIELD = "INPC_NUMBE"

# Attribute fields to copy from the input layer onto each buffer layer. Fields
# that are not present in the input are ignored.
PRESERVE_FIELDS = []

# Buffer definitions. The first value is the output layer name (the label used
# in the GeoPackage); the second value is the distance in the layer CRS units.
# The Nature Preserves defaults assume the input data are in meters:
#   76.2 m = 250 ft
#   804.67 m = 0.5 mi
BUFFER_SPECS = [
    ("NPs_250ft_Buffer", 76.2),
    ("NPs_0pt5mi_Buffer", 804.67),
]

# Optional polygon layer used only for erasing buffer areas. This is useful when
# the input layer contains only changed/new polygons, but buffers should avoid
# all known polygons in a complete inventory.
ERASE_POLYGONS_FILE = ""
ERASE_POLYGONS_LAYER = ""

# Preserve the Nature Preserves default: erase only IDs that start with "NP"
# when an erase layer is supplied. Set to "" to keep every erase polygon.
ERASE_ID_PREFIX = "NP"

# When True, larger buffers are turned into rings by subtracting any smaller
# buffers for the same feature. For example, the 0.5 mi Nature Preserves buffer
# excludes the 250 ft buffer for that same site.
ERASE_SMALLER_BUFFERS = True


#%% Function definitions

@dataclass(frozen=True)
class BufferSpec:
    """One output buffer layer definition."""

    layer_name: str
    distance: float


def parse_buffer_spec(spec_text: str) -> BufferSpec:
    """Parse a command-line buffer definition in the form LAYER_NAME=DISTANCE."""

    if "=" not in spec_text:
        raise argparse.ArgumentTypeError(
            "Buffer specs must look like 'Layer_Name=76.2'."
        )

    layer_name, distance_text = spec_text.split("=", 1)
    layer_name = layer_name.strip()

    if not layer_name:
        raise argparse.ArgumentTypeError("Buffer layer name cannot be blank.")

    try:
        distance = float(distance_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Buffer distance must be numeric: {distance_text!r}"
        ) from exc

    if distance <= 0:
        raise argparse.ArgumentTypeError("Buffer distance must be greater than 0.")

    return BufferSpec(layer_name=layer_name, distance=distance)


def buffer_specs_from_pairs(pairs: Sequence[tuple[str, float]]) -> List[BufferSpec]:
    """Convert the editable IDE tuple list to BufferSpec objects."""

    return [BufferSpec(layer_name=str(name), distance=float(distance)) for name, distance in pairs]


def split_csv(value: str) -> List[str]:
    """Return a clean list from a comma-separated command-line value."""

    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def read_vector_layer(path: str, layer: Optional[str]) -> gpd.GeoDataFrame:
    """Read a vector dataset, using a layer name when one is supplied."""

    if layer:
        return gpd.read_file(path, layer=layer)
    return gpd.read_file(path)


def require_projected_crs(gdf: gpd.GeoDataFrame) -> None:
    """Stop early if buffers would be calculated in degrees or unknown units."""

    if gdf.crs is None:
        raise ValueError("Input layer has no CRS. Define a projected CRS first.")
    if not gdf.crs.is_projected:
        raise ValueError(
            "Input CRS is not projected. Reproject before buffering so distances "
            "are measured in linear units instead of degrees."
        )


def prepare_erase_polygons(
    source_polygons: gpd.GeoDataFrame,
    id_field: str,
    erase_polygons_file: Optional[str] = None,
    erase_polygons_layer: Optional[str] = None,
    erase_id_prefix: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """Build the polygon set that should be erased from every buffer.

    If a complete inventory layer is supplied, that layer is used for erasing.
    Any polygons from the current source layer replace matching complete-layer
    geometries, which keeps update workflows from erasing against stale shapes.
    """

    if id_field not in source_polygons.columns:
        raise KeyError(f"ID field {id_field!r} was not found in the input layer.")

    if erase_polygons_file and erase_polygons_layer:
        erase_polygons = read_vector_layer(erase_polygons_file, erase_polygons_layer)
        if erase_polygons.geometry.name != "geometry":
            erase_polygons = erase_polygons.rename_geometry("geometry")

        if id_field not in erase_polygons.columns:
            raise KeyError(
                f"ID field {id_field!r} was not found in the erase polygon layer."
            )

        if erase_polygons.crs is None:
            raise ValueError("Erase polygon layer has no CRS.")
        if erase_polygons.crs != source_polygons.crs:
            erase_polygons = erase_polygons.to_crs(source_polygons.crs)

        if erase_id_prefix:
            erase_polygons = erase_polygons[
                erase_polygons[id_field].astype(str).str.startswith(erase_id_prefix)
            ].copy()

        # Replace old geometries in the erase layer with newer geometries from
        # the source layer when IDs match.
        source_geometry_by_id = pd.DataFrame(
            {
                id_field: source_polygons[id_field],
                "_source_geometry": source_polygons.geometry,
            }
        )
        erase_polygons = erase_polygons.merge(source_geometry_by_id, on=id_field, how="left")
        erase_polygons["geometry"] = erase_polygons["_source_geometry"].combine_first(
            erase_polygons.geometry
        )
        erase_polygons = erase_polygons.drop(columns=["_source_geometry"])
        erase_polygons = gpd.GeoDataFrame(
            erase_polygons,
            geometry="geometry",
            crs=source_polygons.crs,
        )

        # If the current source layer has brand-new IDs that are not in the
        # complete inventory yet, add them to the erase set.
        missing_ids = set(source_polygons[id_field]) - set(erase_polygons[id_field])
        if missing_ids:
            new_polygons = source_polygons[source_polygons[id_field].isin(missing_ids)]
            erase_polygons = pd.concat([erase_polygons, new_polygons], ignore_index=True)
            erase_polygons = gpd.GeoDataFrame(
                erase_polygons,
                geometry="geometry",
                crs=source_polygons.crs,
            )
    else:
        erase_polygons = source_polygons.copy()

    return erase_polygons


def subtract_optional_geometry(base_geometry, erase_geometry):
    """Subtract erase_geometry when it exists; otherwise return base_geometry."""

    if erase_geometry is None:
        return base_geometry
    try:
        if pd.isna(erase_geometry):
            return base_geometry
    except (TypeError, ValueError):
        pass
    if getattr(erase_geometry, "is_empty", False):
        return base_geometry
    return base_geometry.difference(erase_geometry)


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


def create_exclusive_polygon_buffers(
    input_file: str,
    input_layer: str,
    output_file: str,
    buffer_specs: Sequence[BufferSpec],
    id_field: str = ID_FIELD,
    preserve_fields: Optional[Iterable[str]] = None,
    erase_polygons_file: Optional[str] = None,
    erase_polygons_layer: Optional[str] = None,
    erase_id_prefix: Optional[str] = ERASE_ID_PREFIX,
    erase_smaller_buffers: bool = True,
) -> List[str]:
    """Create one output layer for each exclusive buffer definition.

    Each buffer is first drawn around the source polygons, then all erase
    polygons are removed. If erase_smaller_buffers is True, larger buffers also
    have smaller same-feature buffers removed so the outputs are non-overlapping
    rings.
    """

    if not buffer_specs:
        raise ValueError("At least one buffer spec is required.")

    source_polygons = read_vector_layer(input_file, input_layer)
    if source_polygons.geometry.name != "geometry":
        source_polygons = source_polygons.rename_geometry("geometry")
    if source_polygons.empty:
        raise ValueError("Input layer has no features.")
    require_projected_crs(source_polygons)

    erase_polygons = prepare_erase_polygons(
        source_polygons=source_polygons,
        id_field=id_field,
        erase_polygons_file=erase_polygons_file,
        erase_polygons_layer=erase_polygons_layer,
        erase_id_prefix=erase_id_prefix,
    )
    all_erase_geometry = unary_union(erase_polygons.geometry)

    fields_to_keep = [id_field]
    for field in preserve_fields or []:
        if field in source_polygons.columns and field not in fields_to_keep:
            fields_to_keep.append(field)

    # Process in distance order so the "subtract smaller buffers" behavior is
    # predictable even if the specs are listed out of order.
    sorted_specs = sorted(buffer_specs, key=lambda spec: spec.distance)
    previous_buffers_by_id = {}
    written_layers: List[str] = []

    for spec in sorted_specs:
        print(f"Creating {spec.layer_name!r} at distance {spec.distance}...")

        base_buffers = source_polygons[fields_to_keep + ["geometry"]].copy()
        base_buffers["geometry"] = base_buffers.geometry.buffer(spec.distance)
        dissolved = base_buffers.dissolve(by=id_field, as_index=False)

        exclusive = dissolved.copy()
        exclusive["geometry"] = exclusive.geometry.difference(all_erase_geometry)

        if erase_smaller_buffers and previous_buffers_by_id:
            previous_df = pd.DataFrame(
                {
                    id_field: list(previous_buffers_by_id.keys()),
                    "_previous_buffer_geometry": list(previous_buffers_by_id.values()),
                }
            )
            exclusive = exclusive.merge(previous_df, on=id_field, how="left")
            exclusive["geometry"] = exclusive.apply(
                lambda row: subtract_optional_geometry(
                    row.geometry,
                    row.get("_previous_buffer_geometry"),
                ),
                axis=1,
            )
            exclusive = exclusive.drop(columns=["_previous_buffer_geometry"])
            exclusive = gpd.GeoDataFrame(exclusive, geometry="geometry", crs=source_polygons.crs)

        write_geopackage_layer(exclusive, output_file, spec.layer_name)
        written_layers.append(spec.layer_name)

        # Store this distance's full dissolved buffer so larger buffers can be
        # turned into rings for the same ID.
        for _, row in dissolved.iterrows():
            feature_id = row[id_field]
            if feature_id in previous_buffers_by_id:
                previous_buffers_by_id[feature_id] = unary_union(
                    [previous_buffers_by_id[feature_id], row.geometry]
                )
            else:
                previous_buffers_by_id[feature_id] = row.geometry

    return written_layers


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Create exclusive polygon buffer layers. Buffer labels and distances "
            "are provided as editable variables or repeated --buffer arguments."
        )
    )
    parser.add_argument("--input-file", required=True, help="Input vector file.")
    parser.add_argument("--input-layer", required=True, help="Input layer name.")
    parser.add_argument("--output-file", required=True, help="Output GeoPackage.")
    parser.add_argument(
        "--id-field",
        default=ID_FIELD,
        help=f"Unique ID field. Default: {ID_FIELD}",
    )
    parser.add_argument(
        "--preserve-fields",
        default="",
        help="Comma-separated attribute fields to copy to buffer layers.",
    )
    parser.add_argument(
        "--buffer",
        action="append",
        type=parse_buffer_spec,
        default=[],
        metavar="LAYER=DISTANCE",
        help=(
            "Output layer label and buffer distance. May be repeated. "
            "Default: NPs_250ft_Buffer=76.2 and NPs_0pt5mi_Buffer=804.67"
        ),
    )
    parser.add_argument(
        "--erase-polygons-file",
        default="",
        help="Optional complete polygon inventory used to erase buffer areas.",
    )
    parser.add_argument(
        "--erase-polygons-layer",
        default="",
        help="Layer name inside --erase-polygons-file.",
    )
    parser.add_argument(
        "--erase-id-prefix",
        default=ERASE_ID_PREFIX,
        help="Only erase polygons whose ID starts with this text. Use '' for all.",
    )
    parser.add_argument(
        "--no-erase-smaller-buffers",
        action="store_true",
        help="Do not subtract smaller same-feature buffers from larger buffers.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from the command line or from the editable IDE settings."""

    if argv is None:
        argv = sys.argv[1:]

    if argv:
        args = build_parser().parse_args(argv)
        buffer_specs = args.buffer or buffer_specs_from_pairs(BUFFER_SPECS)
        preserve_fields = split_csv(args.preserve_fields)
        input_file = args.input_file
        input_layer = args.input_layer
        output_file = args.output_file
        id_field = args.id_field
        erase_polygons_file = args.erase_polygons_file
        erase_polygons_layer = args.erase_polygons_layer
        erase_id_prefix = args.erase_id_prefix
        erase_smaller_buffers = not args.no_erase_smaller_buffers
    else:
        if not INPUT_FILE or not OUTPUT_FILE:
            build_parser().print_help()
            print(
                "\nNo command-line arguments were supplied. To run from an IDE, "
                "fill in INPUT_FILE and OUTPUT_FILE in the editable settings cell."
            )
            return 2

        buffer_specs = buffer_specs_from_pairs(BUFFER_SPECS)
        preserve_fields = PRESERVE_FIELDS
        input_file = INPUT_FILE
        input_layer = INPUT_LAYER
        output_file = OUTPUT_FILE
        id_field = ID_FIELD
        erase_polygons_file = ERASE_POLYGONS_FILE
        erase_polygons_layer = ERASE_POLYGONS_LAYER
        erase_id_prefix = ERASE_ID_PREFIX
        erase_smaller_buffers = ERASE_SMALLER_BUFFERS

    written_layers = create_exclusive_polygon_buffers(
        input_file=input_file,
        input_layer=input_layer,
        output_file=output_file,
        buffer_specs=buffer_specs,
        id_field=id_field,
        preserve_fields=preserve_fields,
        erase_polygons_file=erase_polygons_file,
        erase_polygons_layer=erase_polygons_layer,
        erase_id_prefix=erase_id_prefix,
        erase_smaller_buffers=erase_smaller_buffers,
    )

    print(f"Wrote {len(written_layers)} buffer layer(s) to {output_file}:")
    for layer in written_layers:
        print(f"  - {layer}")
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
