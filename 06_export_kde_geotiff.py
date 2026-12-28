"""
Export KDE Density Surface to GeoTIFF (for QGIS Visualization and Exploration)

Reads the saved KDE grid (kde_surfaces.npz) and writes it out as a
georeferenced GeoTIFF raster in EPSG:27700 (British National Grid),
so it can be loaded directly into QGIS and symbolised as a heatmap.

Two sets of rasters are written:
  kde_ksi_density_bw{bw}m.tif   raw KDE density (per m2), full rectangular grid
  kde_ksi_per_km2_bw{bw}m.tif   approximate KSI collisions per km2 over 2021-2025,
                                clipped to the ward boundaries (same units and colour
                                scale 0-160 as Figures 4 and 5 in the report)
"""

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin

WORK_DIR = "work"
OUT_DIR = "output"
N_KSI = 18366          # KSI collisions with coordinates used in 05 (Section 4.1.1)


# 1. Load the saved grid + density surfaces

data = np.load(f"{WORK_DIR}/kde_surfaces.npz")
xx, yy = data["xx"], data["yy"]
grid_res = int(data["grid_res"])
chosen_bw = int(data["chosen_bandwidth"])

minx = xx.min()
maxy = yy.max()  # top-left corner - rasters are written top-down


# 2. Build the affine transform (maps pixel row/col -> BNG coordinates)

transform = from_origin(minx, maxy, grid_res, grid_res)


# 3. Write one GeoTIFF per bandwidth tested (200 / 250 / 800m)
#    so you can compare them in QGIS too, not just in the PNG

for bw in [200, 250, 800]:
    density = data[f"density_{bw}"]
    # imshow used np.rot90 for display; for the raster we need the
    # array oriented north-up, i.e. row 0 = highest y (north)
    raster_array = np.rot90(density).astype("float32")

    out_path = f"{OUT_DIR}/kde_ksi_density_bw{bw}m.tif"
    with rasterio.open(
        out_path, "w",
        driver="GTiff",
        height=raster_array.shape[0],
        width=raster_array.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:27700",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(raster_array, 1)
    print(f"Saved: {out_path}  (bandwidth={bw}m, shape={raster_array.shape})")


# 4. QGIS-ready rasters in KSI collisions per km2, clipped to the wards
#    density (per m2) x number of KSI points x 1,000,000 = KSI per km2 (5 years)
#    Cells outside the Greater London ward boundaries are set to NoData.

wards = gpd.read_file(f"{WORK_DIR}/wards_bng.gpkg", layer="wards", engine="pyogrio")
shape = np.rot90(data["density_250"]).shape
outside = geometry_mask(wards.geometry, out_shape=shape, transform=transform, invert=False)

for bw in [200, 250, 800]:
    per_km2 = np.rot90(data[f"density_{bw}"]).astype("float64") * N_KSI * 1_000_000
    per_km2[outside] = np.nan
    out_path = f"{OUT_DIR}/kde_ksi_per_km2_bw{bw}m.tif"
    with rasterio.open(
        out_path, "w",
        driver="GTiff",
        height=shape[0],
        width=shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:27700",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(per_km2.astype("float32"), 1)
    print(f"Saved: {out_path}  (KSI per km2, max {np.nanmax(per_km2):.0f}, clipped to wards)")

print(f"\nChosen bandwidth for main analysis: {chosen_bw}m "
      f"-> use kde_ksi_density_bw{chosen_bw}m.tif as the primary layer in QGIS")
