"""
03_create_collision_points.py

Purpose: Convert each collision in the merged STATS19 dataset into a point
geometry (from the longitude and latitude columns) and save the points as a
GeoPackage (.gpkg).
"""

from pathlib import Path

import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# 1) File paths 
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_CSV = SCRIPT_DIR / "output" / "london_collisions_merged.csv"  
OUTPUT_GPKG = SCRIPT_DIR / "output" / "london_collisions_points.gpkg"

OUTPUT_LAYER_NAME = "collisions"

# create the output folder 
OUTPUT_GPKG.parent.mkdir(parents=True, exist_ok=True)

LON_COL = "longitude"
LAT_COL = "latitude"
SOURCE_CRS = "EPSG:4326"  # WGS84, the standard CRS for GPS (degree) coordinates

# 2) Read the merged collision file
df = pd.read_csv(INPUT_CSV, low_memory=False)
print(f"Total rows: {len(df):,}")

# 3) Remove rows with missing coordinates
missing_mask = df[LON_COL].isna() | df[LAT_COL].isna()
n_missing = missing_mask.sum()
if n_missing > 0:
    print(f"WARNING: {n_missing} rows have missing coordinates and will be removed.")
    print(df.loc[missing_mask, ["collision_index"]] if "collision_index" in df.columns else df.loc[missing_mask].head())

df_clean = df.loc[~missing_mask].copy()
print(f"Rows used to create points: {len(df_clean):,}")

# 4) Create the point geometry
geometry = [Point(xy) for xy in zip(df_clean[LON_COL], df_clean[LAT_COL])]
gdf = gpd.GeoDataFrame(df_clean, geometry=geometry, crs=SOURCE_CRS)

# 5) Quick check: are the coordinate bounds consistent with London?
minx, miny, maxx, maxy = gdf.total_bounds
print(f"Coordinate bounds -> lon: [{minx:.4f}, {maxx:.4f}]  lat: [{miny:.4f}, {maxy:.4f}]")
# London should be roughly within lon -0.6 to 0.3 and lat 51.2 to 51.7

# 6) Save as GeoPackage
gdf.to_file(OUTPUT_GPKG, layer=OUTPUT_LAYER_NAME, driver="GPKG")
print(f"Saved: {OUTPUT_GPKG} (layer: {OUTPUT_LAYER_NAME})")
