"""
15_monthly_collisions_plot.py
Monthly number of recorded collisions in Greater London, 2021-2025 (STATS19).
Writes two separate figures:
  output/monthly_collisions_all.png    all collisions, Slight and Serious
  output/monthly_collisions_fatal.png  Fatal collisions
and the monthly counts in output/monthly_collisions_counts.csv.

Dates are read from the merged CSV, where they are stored as text in the
original STATS19 day/month/year form. (The Excel copy of the merged file is not
used: Excel turned part of the dates into real dates with day and month swapped.)
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
SRC = BASE / "data" / "stats19_london" / "london_collisions_merged.csv"

df = pd.read_csv(SRC, usecols=["date", "collision_severity"], low_memory=False)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
df["date"] = df["date"].dt.to_period("M").dt.to_timestamp()
df["severity_class"] = df["collision_severity"].map({1: "Fatal", 2: "Serious", 3: "Slight"})
print("Collisions per year:")
print(df["date"].dt.year.value_counts().sort_index().to_string(), "\n")

monthly = (df.groupby(["date", "severity_class"]).size()
             .unstack(fill_value=0)
             .reindex(columns=["Slight", "Serious", "Fatal"], fill_value=0))
monthly.insert(0, "All collisions", monthly.sum(axis=1))
monthly.to_csv(BASE / "output" / "monthly_collisions_counts.csv")

COLORS = {"All collisions": "#1f77b4", "Slight": "#2ca02c",
          "Serious": "#ff7f0e", "Fatal": "#d62728"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


def style_axes(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Date")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


# Figure A: all collisions, Slight, Serious
fig, ax = plt.subplots(figsize=(11, 5.5))
for col in ["All collisions", "Slight", "Serious"]:
    ax.plot(monthly.index, monthly[col], marker="o", ms=4.5, lw=1.6,
            color=COLORS[col], label=col)
style_axes(ax, "Number of collisions")
ax.legend(frameon=False, ncol=3, loc="lower center")
fig.savefig(BASE / "output" / "monthly_collisions_all.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)

# Figure B: Fatal collisions
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(monthly.index, monthly["Fatal"], marker="o", ms=4.5, lw=1.6,
        color=COLORS["Fatal"], label="Fatal")
style_axes(ax, "Number of Fatal collisions")
ax.legend(frameon=False, loc="upper right")
fig.savefig(BASE / "output" / "monthly_collisions_fatal.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)
print("Saved monthly_collisions_all.png, monthly_collisions_fatal.png and counts csv")
