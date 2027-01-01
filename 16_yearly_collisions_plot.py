"""
16_yearly_collisions_plot.py
Total recorded collisions in Greater London by year, 2021-2025 (STATS19).
Redraws Figure 1 in the same style as the original Excel chart.

Input : output/london_collisions_model_ready.csv
Output: output/collisions_by_year.png
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

BASE = Path(__file__).resolve().parent
SRC = BASE / "output" / "london_collisions_model_ready.csv"
OUT = BASE / "output" / "collisions_by_year.png"

df = pd.read_csv(SRC, usecols=["collision_index"], dtype={"collision_index": str})
counts = df["collision_index"].str[:4].astype(int).value_counts().sort_index()
print(counts.to_string())

LINE = "#4A7EBB"      # blue of the Excel chart
GRID = "#D9D9D9"
AXIS = "#868686"

plt.rcParams["font.family"] = ["Calibri", "Carlito", "DejaVu Sans"]
fig = plt.figure(figsize=(7.08, 3.51), dpi=200)
ax = fig.add_axes([0.125, 0.19, 0.60, 0.62])

ax.plot(counts.index.astype(str), counts.values, color=LINE, lw=2.6,
        marker="o", ms=5.5, label="Number of collisions", clip_on=False)

ax.set_ylim(19500, 24000)
ax.yaxis.set_major_locator(FixedLocator(range(19500, 24001, 500)))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
ax.grid(axis="y", color=GRID, lw=0.9)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(AXIS)
ax.tick_params(axis="y", length=0, labelsize=8.5)
ax.tick_params(axis="x", length=0, labelsize=8.5)
ax.set_xlim(-0.5, len(counts) - 0.5)
ax.set_ylabel("Number of collisions", fontsize=8.5, fontweight="bold")
ax.set_xlabel("Year", fontsize=8.5, fontweight="bold")

fig.text(0.5, 0.925, "London Collisions by Year", ha="center", va="center",
         fontsize=17, fontweight="bold")
ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False,
          fontsize=8.5, handlelength=1.6)

# thin light-grey frame around the whole chart, as in Excel
fig.patches.append(plt.Rectangle((0.002, 0.003), 0.996, 0.994,
                                 transform=fig.transFigure, fill=False,
                                 edgecolor=GRID, lw=1.0))
fig.savefig(OUT, dpi=200)
print("Saved", OUT)
