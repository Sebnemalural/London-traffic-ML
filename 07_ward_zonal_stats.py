"""
Ward-level Zonal Statistics from KDE Density Surface

aggregates the KSI-only KDE density surface
(bandwidth=250m) to each of London's 704 ward
polygons, producing mean/max/std density per ward. It will provide a
basis for identifying and ranking KSI hotspot wards, and
for linking KDE hotspots to ward-level SHAP findings in next steps.
"""

import pandas as pd
import geopandas as gpd
from rasterstats import zonal_stats

WORK_DIR = "work"
OUT_DIR = "output"

RASTER_PATH = f"{OUT_DIR}/kde_ksi_density_bw250m.tif"
WARDS_PATH = f"{WORK_DIR}/wards_bng.gpkg"
N_KSI = 18366   # KSI collisions with coordinates used in 05


# 1. Load wards

wards = gpd.read_file(WARDS_PATH, layer="wards", engine="pyogrio")
print(f"Wards: {len(wards)} polygons")


# 2. Zonal statistics - mean/max/std KSI density per ward

stats = zonal_stats(wards, RASTER_PATH, stats=["mean", "max", "std", "count"])
stats_df = pd.DataFrame(stats).rename(columns={
    "mean": "ksi_density_mean",
    "max": "ksi_density_max",
    "std": "ksi_density_std",
    "count": "n_raster_cells",
})
ward_density = wards[["ward_code", "ward_name"]].join(stats_df)

# Ward area, and mean density converted to KSI collisions per km2:
# density (per m2) x number of KSI points x 1,000,000
ward_density["area_km2"] = wards.geometry.area / 1_000_000
ward_density["ksi_per_km2"] = ward_density["ksi_density_mean"] * N_KSI * 1_000_000


# 3. Rank wards by mean KSI density (primary hotspot ranking metric) and save

ward_density = ward_density.sort_values("ksi_density_mean", ascending=False)
ward_density.to_csv(f"{OUT_DIR}/ward_ksi_density_stats.csv", index=False)
print(f"Saved: {OUT_DIR}/ward_ksi_density_stats.csv")

# also save as gpkg (geometry + stats) for QGIS mapping
ward_density_gdf = wards.merge(ward_density[["ward_code", "ksi_density_mean",
                                              "ksi_density_max", "ksi_density_std",
                                              "area_km2", "ksi_per_km2"]],
                                on="ward_code")
ward_density_gdf.to_file(f"{OUT_DIR}/ward_ksi_density.gpkg", layer="ward_density", driver="GPKG", engine="pyogrio")
print(f"Saved: {OUT_DIR}/ward_ksi_density.gpkg")
