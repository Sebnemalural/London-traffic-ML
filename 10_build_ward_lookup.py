"""
Build Collision -> Ward Lookup Table
========================================
Supports ward-disaggregated SHAP (RQ3, Section 3.7). The modelling
features (09_encoding.py) deliberately exclude ward/location
information so the model learns generalisable relationships rather
than place-based shortcuts. This script instead builds a SEPARATE
lookup - which ward each collision falls in - using a spatial join,
entirely outside the modelling pipeline. It is joined back onto
test-set SHAP values after the fact, via collision_index, never used
as a model input.
"""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

DATA_DIR = "data"
WORK_DIR = "work"
OUT_DIR = "output"

# ------------------------------------------------------------
# 1. Load collision points. Rebuilt directly from the BNG
#    easting/northing columns (same approach as 05_kde_hotspot_analysis.py)
#    rather than relying on the WGS84 geometry already stored in the
#    gpkg, so this stays on one consistent, reprojection-free CRS.
# ------------------------------------------------------------
cols_gdf = gpd.read_file(f"{OUT_DIR}/london_collisions_points.gpkg", engine="pyogrio")
print(f"Loaded {len(cols_gdf):,} collision points")

before = len(cols_gdf)
cols_gdf = cols_gdf.dropna(subset=["location_easting_osgr", "location_northing_osgr"]).copy()
print(f"Dropped {before - len(cols_gdf):,} rows with missing BNG coordinates")

cols_gdf["geometry"] = [
    Point(xy) for xy in zip(cols_gdf["location_easting_osgr"], cols_gdf["location_northing_osgr"])
]
cols_gdf = cols_gdf.set_geometry("geometry")
cols_gdf = cols_gdf.set_crs(epsg=27700, allow_override=True)

collisions = cols_gdf[["collision_index", "geometry"]]

# ------------------------------------------------------------
# 2. Load ward polygons (already in BNG - see 04_prepare_wards.py)
# ------------------------------------------------------------
wards = gpd.read_file(f"{WORK_DIR}/wards_bng.gpkg", layer="wards", engine="pyogrio")
print(f"Loaded {len(wards):,} ward polygons, CRS={wards.crs}")
assert str(collisions.crs) == str(wards.crs), "CRS mismatch - stop and check"

# ------------------------------------------------------------
# 3. Spatial join: which ward polygon contains each collision point
# ------------------------------------------------------------
joined = gpd.sjoin(collisions, wards[["ward_code", "ward_name", "geometry"]],
                    how="left", predicate="within")

n_unmatched = joined["ward_code"].isna().sum()
print(f"\nCollisions with no matching ward: {n_unmatched:,} "
      f"({n_unmatched / len(joined):.2%}) - likely points just outside ward boundaries")

lookup = joined[["collision_index", "ward_code", "ward_name"]].drop_duplicates(subset="collision_index")

out_path = f"{OUT_DIR}/collision_ward_lookup.csv"
lookup.to_csv(out_path, index=False)
print(f"\nSaved: {out_path} ({len(lookup):,} rows)")
print(lookup.head())
