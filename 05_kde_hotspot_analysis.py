"""
Spatial Analysis - Kernel Density Estimation for KSI Hotspots
4.1. Builds a continuous KDE density surface for
KSI (Killed or Seriously Injured) collisions across Greater London,
using British National Grid (EPSG:27700) coordinates already present
in the merged STATS19 dataset (location_easting_osgr / northing_osgr).

Output:
  - sensitivity comparison map (3 bandwidths)
  - final chosen-bandwidth hotspot map, with ward boundaries overlaid
  - saved density grids (npz), used by 06 (GeoTIFF export) and 07 (ward zonal stats)
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from sklearn.neighbors import KernelDensity

WORK_DIR = "work"
OUT_DIR = "output"

# 
# 1. Load collisions, keep KSI only, use existing BNG coordinates
# 
df = pd.read_csv(f"{OUT_DIR}/london_collisions_merged.csv", low_memory=False)
df = df.dropna(subset=["location_easting_osgr", "location_northing_osgr"])

ksi = df[df["collision_severity"].isin([1, 2])]
print(f"Total collisions: {len(df):,} | KSI collisions used for KDE: {len(ksi):,} "
      f"({len(ksi)/len(df):.1%})")

coords = ksi[["location_easting_osgr", "location_northing_osgr"]].to_numpy()


# 2. Load ward boundaries - defines study extent

wards = gpd.read_file(f"{WORK_DIR}/wards_bng.gpkg", layer="wards", engine="pyogrio")
minx, miny, maxx, maxy = wards.total_bounds
print(f"Study area extent (BNG): x[{minx:.0f}, {maxx:.0f}]  y[{miny:.0f}, {maxy:.0f}]")



# 3. Build evaluation grid over the study extent

GRID_RES = 100  # metres per grid cell
pad = 1000  # 1km padding around ward extent
xx, yy = np.mgrid[minx - pad:maxx + pad:GRID_RES, miny - pad:maxy + pad:GRID_RES]
grid_coords = np.vstack([xx.ravel(), yy.ravel()]).T
print(f"\nGrid: {xx.shape[0]} x {xx.shape[1]} cells @ {GRID_RES}m resolution "
      f"({len(grid_coords):,} points)")

# 
# 4. Sensitivity analysis - 3 bandwidths, epanechnikov kernel
# 
bandwidths_to_test = [200, 250, 800]  # metres

def compute_density(bw):
    kde = KernelDensity(bandwidth=bw, kernel="epanechnikov")
    kde.fit(coords)
    log_dens = kde.score_samples(grid_coords)
    dens = np.exp(log_dens).reshape(xx.shape)
    return dens

densities = {bw: compute_density(bw) for bw in bandwidths_to_test}

# 5. Sensitivity comparison figure


# Units: density (per m2) x number of KSI points x 1,000,000 = approximate number of
# KSI collisions per km2 over the whole study period (2021-2025).

PER_KM2 = len(ksi) * 1_000_000
CMAP = "YlOrRd"
COLOUR_MAX = 160                          # KSI collisions per km2
ZOOM = (526000, 538000, 177000, 186500)   # central London window (xmin, xmax, ymin, ymax, BNG)
extent = [minx - pad, maxx + pad, miny - pad, maxy + pad]

def to_map(dens):
    """Rotate the grid for display, convert to KSI per km2 and blank out the area outside the wards."""
    arr = np.rot90(dens) * PER_KM2
    inside = rasterize(
        [(geom, 1) for geom in wards.geometry],
        out_shape=arr.shape,
        transform=from_bounds(extent[0], extent[2], extent[1], extent[3], arr.shape[1], arr.shape[0]),
        fill=0, dtype="uint8",
    ).astype(bool)
    return np.where(inside, arr, np.nan)

panels = {bw: to_map(densities[bw]) for bw in bandwidths_to_test}

fig, axes = plt.subplots(2, len(bandwidths_to_test), figsize=(13, 8.0), facecolor="white")
fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.15, hspace=0.08, wspace=0.04)
for j, bw in enumerate(bandwidths_to_test):
    for i in range(2):
        ax = axes[i, j]
        im = ax.imshow(panels[bw], cmap=CMAP, vmin=0, vmax=COLOUR_MAX,
                       extent=extent, interpolation="nearest")
        wards.boundary.plot(ax=ax, linewidth=0.25 if i == 0 else 0.5, color="#555555", alpha=0.55)
        if i == 0:
            ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
            ax.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2],
                                   fill=False, edgecolor="#1f4e9c", linewidth=1.2))
            ax.set_title(f"Bandwidth {bw} m", fontsize=12, fontweight="bold")
        else:
            ax.set_xlim(ZOOM[0], ZOOM[1]); ax.set_ylim(ZOOM[2], ZOOM[3])
            for sp in ax.spines.values():
                sp.set_edgecolor("#1f4e9c"); sp.set_linewidth(1.2)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(""); ax.set_ylabel("")
axes[0, 0].set_ylabel("Greater London", fontsize=11)
axes[1, 0].set_ylabel("Central London (zoom)", fontsize=11)
cax = fig.add_axes([0.28, 0.07, 0.44, 0.022])
cbar = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
cbar.set_label("KSI collisions per km\u00b2 over 2021\u20132025 (approximate, same scale in all panels)")
fig.suptitle("KDE bandwidth sensitivity: KSI collision density, Greater London", fontsize=13, y=0.975)
plt.savefig(f"{OUT_DIR}/kde_bandwidth_sensitivity.png", dpi=200, bbox_inches="tight", facecolor="white")
print(f"\nSaved: {OUT_DIR}/kde_bandwidth_sensitivity.png")


# 6. Final chosen bandwidth 

CHOSEN_BANDWIDTH = 250  
final_map = to_map(densities[CHOSEN_BANDWIDTH])

fig, ax = plt.subplots(figsize=(11, 9), facecolor="white")
im = ax.imshow(final_map, cmap=CMAP, vmin=0, vmax=COLOUR_MAX, extent=extent, interpolation="nearest")
wards.boundary.plot(ax=ax, linewidth=0.25, color="#555555", alpha=0.55)
ax.set_title(f"KSI Collision Density (KDE, bandwidth={CHOSEN_BANDWIDTH} m)\n"
             f"Greater London, 2021-2025  (n={len(ksi):,} KSI collisions)", fontsize=12)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(""); ax.set_ylabel("")
cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, extend="max")
cbar.set_label("KSI collisions per km\u00b2 over 2021\u20132025 (approximate)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/kde_hotspot_map_final.png", dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved: {OUT_DIR}/kde_hotspot_map_final.png")


# 7. Save the density grids 

np.savez(
    f"{WORK_DIR}/kde_surfaces.npz",
    xx=xx, yy=yy,
    density_200=densities[200], density_250=densities[250], density_800=densities[800],
    chosen_bandwidth=CHOSEN_BANDWIDTH,
    grid_res=GRID_RES,
)
print(f"Saved: {WORK_DIR}/kde_surfaces.npz")
