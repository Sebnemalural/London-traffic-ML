"""
Prepare Ward Boundaries in British National Grid (EPSG:27700)
The London ward boundary shapefile in data/ is in WGS84 (lat/lon) - this reprojects it to
British National Grid (matching the STATS19 easting/northing
coordinates) and standardises the column names to ward_code /
ward_name, then saves it as a GeoPackage for the KDE and zonal
stats scripts to read.
"""

import os
import geopandas as gpd

DATA_DIR = "data"
WORK_DIR = "work"

SRC_SHP = f"{DATA_DIR}/London_wards.shp"

wards = gpd.read_file(SRC_SHP, engine="pyogrio")
print(f"Loaded {len(wards)} ward polygons from {SRC_SHP}")
print(f"Original CRS: {wards.crs}")
print(f"Columns: {list(wards.columns)}")

wards_bng = wards.to_crs(epsg=27700)

# Standardise column names expected by 05_kde_hotspot_analysis.py
# and 07_ward_zonal_stats.py
wards_bng = wards_bng.rename(columns={"reference": "ward_code", "name": "ward_name"})

# "fid" is a reserved field name in GPKG (used for the internal primary key) -
# the source shapefile has its own "fid" column, which clashes on write. we are dropping it here to avoid the error.
wards_bng = wards_bng.drop(columns=["fid"], errors="ignore")

os.makedirs(WORK_DIR, exist_ok=True)
out_path = f"{WORK_DIR}/wards_bng.gpkg"
wards_bng.to_file(out_path, layer="wards", driver="GPKG", engine="pyogrio")

print(f"\nSaved: {out_path}  (CRS={wards_bng.crs}, {len(wards_bng)} wards)")
print(wards_bng[["ward_code", "ward_name"]].head())
