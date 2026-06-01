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

"""Summarize raster values from an ArcGIS ImageServer by polygon.

The default ImageServer URL and output field names preserve the Illinois DEM
workflow used for the Nature Preserves project. The rest of the script is
generic: point it at another ImageServer and change the stat prefix/units if
you want to summarize a different raster.
"""

#%% Package imports

from __future__ import annotations

import argparse
import sys
from typing import Dict, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.io import MemoryFile
from rasterio.mask import mask
from shapely.geometry import mapping


#%% Editable settings for IDE users

INPUT_FILE = ""
INPUT_LAYER = "NP_Sites"
OUTPUT_FILE = ""

ID_FIELD = "INPC_NUMBE"

IMAGE_SERVER_URL = (
    "https://data.isgs.illinois.edu/arcgis/rest/services/"
    "Elevation/IL_Statewide_Lidar_DEM_WGS/ImageServer/exportImage"
)
IMAGE_SERVER_CRS = "EPSG:3857"
IMAGE_SERVER_BBOX_SR = "102100"
IMAGE_SERVER_IMAGE_SR = "102100"

MAX_IMAGE_WIDTH = 3000
MAX_IMAGE_HEIGHT = 1000
PIXEL_SIZE = 0.304800609601219
REQUEST_TIMEOUT_SECONDS = 120

STAT_PREFIX = "DEM"
STAT_UNITS = "ft"
POSITIVE_VALUES_ONLY = True


#%% Function definitions

def stat_field_names(prefix: str, units: str) -> Dict[str, str]:
    """Return output field names for common raster summary statistics."""

    return {
        "min": f"{prefix}_Min_{units}",
        "max": f"{prefix}_Max_{units}",
        "relief": f"{prefix}_Relief_{units}",
        "mean": f"{prefix}_Mean_{units}",
        "median": f"{prefix}_Median_{units}",
        "std": f"{prefix}_StDev_{units}",
    }


def empty_stats(prefix: str, units: str) -> Dict[str, Optional[float]]:
    """Return empty statistic values using the configured output field names."""

    return {field_name: None for field_name in stat_field_names(prefix, units).values()}


def fetch_raster_from_image_server(
    bbox: Tuple[float, float, float, float],
    size: Tuple[int, int],
    image_server_url: str,
    bbox_sr: str,
    image_sr: str,
    timeout_seconds: int,
) -> MemoryFile:
    """Request one TIFF image chunk from an ArcGIS ImageServer."""

    params = {
        "f": "image",
        "format": "tiff",
        "bbox": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
        "bboxSR": bbox_sr,
        "imageSR": image_sr,
        "size": f"{size[0]},{size[1]}",
    }
    response = requests.get(
        image_server_url,
        params=params,
        stream=True,
        timeout=timeout_seconds,
    )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    if "image/tiff" not in content_type and "image/tif" not in content_type:
        raise RuntimeError(f"Server did not return a TIFF. Headers: {response.headers}")

    return MemoryFile(response.content)


def compute_stats_from_image_chunks(
    original_geometry,
    original_crs,
    image_server_url: str = IMAGE_SERVER_URL,
    image_server_crs: str = IMAGE_SERVER_CRS,
    bbox_sr: str = IMAGE_SERVER_BBOX_SR,
    image_sr: str = IMAGE_SERVER_IMAGE_SR,
    max_image_width: int = MAX_IMAGE_WIDTH,
    max_image_height: int = MAX_IMAGE_HEIGHT,
    pixel_size: float = PIXEL_SIZE,
    request_timeout_seconds: int = REQUEST_TIMEOUT_SECONDS,
    stat_prefix: str = STAT_PREFIX,
    stat_units: str = STAT_UNITS,
    positive_values_only: bool = POSITIVE_VALUES_ONLY,
) -> Dict[str, Optional[float]]:
    """Fetch raster chunks for one polygon and compute summary statistics."""

    projected_geometry = (
        gpd.GeoSeries([original_geometry], crs=original_crs)
        .to_crs(image_server_crs)
        .iloc[0]
    )
    minx, miny, maxx, maxy = projected_geometry.bounds

    width = maxx - minx
    height = maxy - miny
    x_chunks = max(1, int(np.ceil(width / (max_image_width * pixel_size))))
    y_chunks = max(1, int(np.ceil(height / (max_image_height * pixel_size))))
    x_step = width / x_chunks
    y_step = height / y_chunks

    pixel_values = []

    for x_index in range(x_chunks):
        for y_index in range(y_chunks):
            chunk_minx = minx + x_index * x_step
            chunk_maxx = min(minx + (x_index + 1) * x_step, maxx)
            chunk_miny = miny + y_index * y_step
            chunk_maxy = min(miny + (y_index + 1) * y_step, maxy)

            chunk_width = min(int((chunk_maxx - chunk_minx) / pixel_size), max_image_width)
            chunk_height = min(int((chunk_maxy - chunk_miny) / pixel_size), max_image_height)
            if chunk_width <= 0 or chunk_height <= 0:
                continue

            try:
                with fetch_raster_from_image_server(
                    bbox=(chunk_minx, chunk_miny, chunk_maxx, chunk_maxy),
                    size=(chunk_width, chunk_height),
                    image_server_url=image_server_url,
                    bbox_sr=bbox_sr,
                    image_sr=image_sr,
                    timeout_seconds=request_timeout_seconds,
                ) as memory_file:
                    with memory_file.open() as source:
                        masked, _ = mask(
                            source,
                            [mapping(projected_geometry)],
                            crop=True,
                            nodata=source.nodata,
                        )
                        data = masked[0]
                        valid = data[np.isfinite(data)]
                        if source.nodata is not None:
                            valid = valid[valid != source.nodata]
                        if positive_values_only:
                            valid = valid[valid > 0]
                        if valid.size > 0:
                            pixel_values.extend(valid.tolist())
            except Exception as exc:
                print(f"Warning: could not process image chunk {x_index},{y_index}: {exc}")

    if not pixel_values:
        return empty_stats(stat_prefix, stat_units)

    names = stat_field_names(stat_prefix, stat_units)
    values = np.asarray(pixel_values, dtype=float)
    return {
        names["min"]: round(float(np.min(values)), 2),
        names["max"]: round(float(np.max(values)), 2),
        names["relief"]: round(float(np.ptp(values)), 2),
        names["mean"]: round(float(np.mean(values)), 2),
        names["median"]: round(float(np.median(values)), 2),
        names["std"]: round(float(np.std(values)), 2),
    }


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


def summarize_remote_raster_by_polygon(
    input_file: str,
    input_layer: str,
    output_file: str,
    id_field: str = ID_FIELD,
    image_server_url: str = IMAGE_SERVER_URL,
    image_server_crs: str = IMAGE_SERVER_CRS,
    bbox_sr: str = IMAGE_SERVER_BBOX_SR,
    image_sr: str = IMAGE_SERVER_IMAGE_SR,
    max_image_width: int = MAX_IMAGE_WIDTH,
    max_image_height: int = MAX_IMAGE_HEIGHT,
    pixel_size: float = PIXEL_SIZE,
    request_timeout_seconds: int = REQUEST_TIMEOUT_SECONDS,
    stat_prefix: str = STAT_PREFIX,
    stat_units: str = STAT_UNITS,
    positive_values_only: bool = POSITIVE_VALUES_ONLY,
) -> str:
    """Add remote raster summary statistics to each polygon feature."""

    polygons = gpd.read_file(input_file, layer=input_layer)
    if polygons.empty:
        raise ValueError("Input layer has no features.")
    if polygons.crs is None:
        raise ValueError("Input layer has no CRS.")

    original_crs = polygons.crs
    results = []

    for index, row in polygons.iterrows():
        label = row[id_field] if id_field in polygons.columns else index
        print(f"Getting raster statistics for {label}...")
        stats = compute_stats_from_image_chunks(
            original_geometry=row.geometry,
            original_crs=original_crs,
            image_server_url=image_server_url,
            image_server_crs=image_server_crs,
            bbox_sr=bbox_sr,
            image_sr=image_sr,
            max_image_width=max_image_width,
            max_image_height=max_image_height,
            pixel_size=pixel_size,
            request_timeout_seconds=request_timeout_seconds,
            stat_prefix=stat_prefix,
            stat_units=stat_units,
            positive_values_only=positive_values_only,
        )
        results.append(stats)

    stats_df = pd.DataFrame(results).reset_index(drop=True)
    polygons = polygons.loc[:, ~polygons.columns.duplicated()].reset_index(drop=True)
    for column in stats_df.columns:
        polygons[column] = stats_df[column].values

    write_geopackage_layer(polygons, output_file, input_layer)
    return f"Raster statistics written to layer {input_layer!r} in {output_file}"


#%% Command-line interface

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Summarize remote ImageServer raster values by polygon."
    )
    parser.add_argument("--input-file", required=True, help="GeoPackage containing polygon features.")
    parser.add_argument("--input-layer", required=True, help="Polygon layer name.")
    parser.add_argument("--output-file", required=True, help="Output GeoPackage.")
    parser.add_argument("--id-field", default=ID_FIELD, help=f"Progress label field. Default: {ID_FIELD}")
    parser.add_argument("--image-server-url", default=IMAGE_SERVER_URL, help="ArcGIS ImageServer exportImage URL.")
    parser.add_argument("--image-server-crs", default=IMAGE_SERVER_CRS, help="CRS used by the ImageServer.")
    parser.add_argument("--bbox-sr", default=IMAGE_SERVER_BBOX_SR, help="ImageServer bboxSR value.")
    parser.add_argument("--image-sr", default=IMAGE_SERVER_IMAGE_SR, help="ImageServer imageSR value.")
    parser.add_argument("--max-image-width", type=int, default=MAX_IMAGE_WIDTH, help="Maximum request width in pixels.")
    parser.add_argument("--max-image-height", type=int, default=MAX_IMAGE_HEIGHT, help="Maximum request height in pixels.")
    parser.add_argument("--pixel-size", type=float, default=PIXEL_SIZE, help="Raster pixel size in ImageServer CRS units.")
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT_SECONDS, help="Request timeout in seconds.")
    parser.add_argument("--stat-prefix", default=STAT_PREFIX, help=f"Output stat prefix. Default: {STAT_PREFIX}")
    parser.add_argument("--stat-units", default=STAT_UNITS, help=f"Output stat unit label. Default: {STAT_UNITS}")
    parser.add_argument(
        "--include-non-positive",
        action="store_true",
        help="Include zero and negative raster values in statistics.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run from command-line arguments or from the IDE settings cell."""

    if argv is None:
        argv = sys.argv[1:]

    if argv:
        args = build_parser().parse_args(argv)
        message = summarize_remote_raster_by_polygon(
            input_file=args.input_file,
            input_layer=args.input_layer,
            output_file=args.output_file,
            id_field=args.id_field,
            image_server_url=args.image_server_url,
            image_server_crs=args.image_server_crs,
            bbox_sr=args.bbox_sr,
            image_sr=args.image_sr,
            max_image_width=args.max_image_width,
            max_image_height=args.max_image_height,
            pixel_size=args.pixel_size,
            request_timeout_seconds=args.timeout,
            stat_prefix=args.stat_prefix,
            stat_units=args.stat_units,
            positive_values_only=not args.include_non_positive,
        )
    else:
        if not INPUT_FILE or not OUTPUT_FILE:
            build_parser().print_help()
            print(
                "\nNo command-line arguments were supplied. To run from an IDE, "
                "fill in INPUT_FILE and OUTPUT_FILE."
            )
            return 2

        message = summarize_remote_raster_by_polygon(
            input_file=INPUT_FILE,
            input_layer=INPUT_LAYER,
            output_file=OUTPUT_FILE,
            id_field=ID_FIELD,
            image_server_url=IMAGE_SERVER_URL,
            image_server_crs=IMAGE_SERVER_CRS,
            bbox_sr=IMAGE_SERVER_BBOX_SR,
            image_sr=IMAGE_SERVER_IMAGE_SR,
            max_image_width=MAX_IMAGE_WIDTH,
            max_image_height=MAX_IMAGE_HEIGHT,
            pixel_size=PIXEL_SIZE,
            request_timeout_seconds=REQUEST_TIMEOUT_SECONDS,
            stat_prefix=STAT_PREFIX,
            stat_units=STAT_UNITS,
            positive_values_only=POSITIVE_VALUES_ONLY,
        )

    print(message)
    return 0


#%% Main script run

if __name__ == "__main__":
    raise SystemExit(main())
