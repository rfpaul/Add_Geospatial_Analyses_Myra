# Add Geospatial Analyses

Python utilities for adding spatial-analysis attributes to vector layers. The
scripts are currently configured with defaults from the Illinois Nature
Preserves Site Vulnerability Analysis workflow on the `np-sva` branch, but the
filenames, functions, editable settings, and CLI arguments are generic so the
same tools can be adapted for other projects.

All scripts can be run two ways:

1. In an IDE such as Spyder, PyCharm, or Pyzo: edit the variables in the
   `#%% Editable settings` cell, then run the file.
2. In a shell: pass the required arguments shown by `python script_name.py --help`.

## Setup

Create an environment with the geospatial Python stack, then install the listed
dependencies. Conda/mamba is recommended for this geospatial stack:

```bash
conda env create -f environment.yml
conda activate np-sva-geospatial
```

If you prefer a standard virtual environment, use:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Scripts

| Current script | Previous project-specific name | Purpose |
| --- | --- | --- |
| `create_exclusive_polygon_buffers.py` | `Generate_NP_Buffers.py` | Create mutually exclusive polygon buffer layers. Buffer layer labels and distances are editable variables or repeated `--buffer LAYER=DISTANCE` CLI arguments. |
| `summarize_transportation_lines_by_polygon.py` | `Measure_Roads_and_Rails.py` | Measure primary line lengths, traffic-weighted road metrics, and optional secondary line lengths in site and buffer polygons. Summary-zone labels, prefixes, and distance labels are editable variables or repeated `--summary-zone LAYER:PREFIX:LABEL:DISTANCE` CLI arguments. |
| `summarize_remote_raster_by_polygon.py` | `Extract_Site_DEM_Statistics.py` | Fetch raster chunks from an ArcGIS ImageServer and add min/max/relief/mean/median/stdev fields to polygons. |
| `add_intersecting_range_statistics.py` | `Add_Drift_Thickness.py` | Parse text range labels from intersecting polygons and add min/max fields. |
| `preprocess_line_dataset.py` | `Preprocess_IDOT_Roads.py` | Reproject a line dataset and add a text class field from a numeric code field. |
| `add_intersecting_polygon_attributes.py` | `Add_Intersecting_Attribute_Values.py` | Join one attribute from intersecting polygons onto a target layer. |
| `summarize_intersecting_polygon_area.py` | `Summarize_Intersecting_Polygon_by_Area.py` | Summarize overlay polygon attributes by percent area within each target polygon. |
| `summarize_intersecting_watersheds.py` | `Add_Intersecting_Watersheds.py` | Add intersecting watershed names/codes for configurable HUC layers. |
| `reproject_geopackage_layers.py` | `Reproject_GPKG_Layers.py` | Reproject every layer in a GeoPackage. |
| `export_changed_polygon_features.py` | `Updated_NP_Site_Diff_to_GPKG.py` | Filter updated polygons by an attribute text match, match them to existing polygons by a stable unique attribute, and export filtered records that are new or have changed geometry. |
| `merge_changed_polygon_features.py` | New | Merge the changed/new export into an existing layer by dropping replaced existing records and appending changed/new records. |
| `match_schema_and_transfer_attributes.py` | `Match_ESRI_Schema_with_Join.py` | Match an ESRI-style schema JSON and optionally transfer attributes by a join key. |

## Example Commands

Create the Nature Preserves buffer layers with the default distances:

```bash
python create_exclusive_polygon_buffers.py \
  --input-file sites.gpkg \
  --input-layer NP_Sites \
  --output-file sites_with_buffers.gpkg
```

Override or add buffer definitions:

```bash
python create_exclusive_polygon_buffers.py \
  --input-file sites.gpkg \
  --input-layer NP_Sites \
  --output-file sites_with_buffers.gpkg \
  --buffer NPs_250ft_Buffer=76.2 \
  --buffer NPs_0pt5mi_Buffer=804.67
```

Measure transportation lines in sites and the default buffer layers:

```bash
python summarize_transportation_lines_by_polygon.py \
  --primary-lines-file roads.gpkg \
  --polygon-file sites_with_buffers.gpkg \
  --secondary-lines-file railroads.gpkg \
  --output-file sites_with_transportation.gpkg
```

Customize the summary zones copied back to the site layer:

```bash
python summarize_transportation_lines_by_polygon.py \
  --primary-lines-file roads.gpkg \
  --polygon-file sites_with_buffers.gpkg \
  --summary-zone "NPs_250ft_Buffer:adj_:adjacent buffer:250 ft" \
  --summary-zone "NPs_0pt5mi_Buffer:sur_:surrounding buffer:0.5 mi"
```

Export updated Nature Preserve polygons that are new or have changed
boundaries, while leaving provisional `INPC_NUMBE` values like `NP?` untouched:

```bash
python export_changed_polygon_features.py \
  --updated-features-file updated_protected_lands.gpkg \
  --updated-features-layer Updated_Lands \
  --existing-features-file existing_sites.gpkg \
  --existing-features-layer NPs_Flagged_for_SVAs \
  --output-file changed_sites.gpkg \
  --filter-field INPC_NUMBE \
  --filter-text NP \
  --match-field MANAGED__1
```

Use `--filter-regex` only when the filter text should be interpreted as a
regular expression. To match by another stable field, change `--match-field`,
for example to `SHAPE_ID`.

Merge the changed/new export back into the existing feature inventory:

```bash
python merge_changed_polygon_features.py \
  --existing-features-file existing_sites.gpkg \
  --existing-features-layer NPs_Flagged_for_SVAs \
  --changed-features-file changed_sites.gpkg \
  --changed-features-layer NPs_Flagged_for_SVAs \
  --output-file merged_sites.gpkg \
  --match-field MANAGED__1
```

If the changed/new layer includes `Change_Status`, the merge keeps only
`changed_geometry` and `new_filtered_feature` records by default. Use
`--ignore-status-field` to append every record in the changed/new layer.

## License

These scripts are distributed under the GNU General Public License. Each script
includes the University of Illinois copyright notice requested for work created
as part of official duties at the Illinois State Geological Survey.
