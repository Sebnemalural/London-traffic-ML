"""
STATS19 "Last 5 Years" Downloader for London
==========================================================
Downloads the bundled last-5-years UK road safety CSVs (collisions,
vehicles, casualties) from the Department for Transport, filters to
Greater London, and saves clean CSVs.

Data source: https://www.gov.uk/government/statistical-data-sets/road-safety-open-data
"""

import sys
import requests
import pandas as pd
from pathlib import Path

# Force UTF-8 on stdout so the unicode arrows below don't crash on Windows cp1252.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# ── Configuration ─────────────────────────────────────────────────────────────

# Applying London police force codes in STATS19 to filter collisions to Greater London.
# 1 = Metropolitan Police, 48 = City of London
LONDON_POLICE_FORCE_CODES = [1, 48]

PROJECT_DIR = Path(__file__).parent
RAW_DIR     = PROJECT_DIR / "data" / "stats19_raw"
LONDON_DIR  = PROJECT_DIR / "data" / "stats19_london"
RAW_DIR.mkdir(parents=True, exist_ok=True)
LONDON_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://data.dft.gov.uk/road-accidents-safety-data"

FILES = {
    "collision": "dft-road-casualty-statistics-collision-last-5-years.csv",
    "vehicle":   "dft-road-casualty-statistics-vehicle-last-5-years.csv",
    "casualty":  "dft-road-casualty-statistics-casualty-last-5-years.csv",
}

# Download Helpers

def download(url: str, dest: Path) -> Path:
    """Download url to dest if not already cached."""
    if dest.exists():
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    print(f"  Downloading {url} ...")
    with requests.get(url, timeout=600, stream=True) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                f.write(chunk)
    print(f"  Saved → {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# Step 1: downloading data files

paths = {}
for kind, filename in FILES.items():
    paths[kind] = download(f"{BASE_URL}/{filename}", RAW_DIR / filename)

# Step 2: filter collisions to London 

collisions = pd.read_csv(paths["collision"], low_memory=False)
london_collisions = collisions[
    collisions["police_force"].isin(LONDON_POLICE_FORCE_CODES)
].copy()
print(f"  London collisions: {len(london_collisions):,} / {len(collisions):,} total")

london_indices = set(london_collisions["collision_index"])

#Step 3: filter vehicles & casualties via join on collision_index 


vehicles = pd.read_csv(paths["vehicle"], low_memory=False)
london_vehicles = vehicles[vehicles["collision_index"].isin(london_indices)].copy()
print(f"  London vehicles:   {len(london_vehicles):,} / {len(vehicles):,} total")

casualties = pd.read_csv(paths["casualty"], low_memory=False)
london_casualties = casualties[casualties["collision_index"].isin(london_indices)].copy()
print(f"  London casualties: {len(london_casualties):,} / {len(casualties):,} total")

# Step 4: save filtered London CSVs 


outputs = {
    "london_collisions_last5y.csv": london_collisions,
    "london_vehicles_last5y.csv":   london_vehicles,
    "london_casualties_last5y.csv": london_casualties,
}

for name, df in outputs.items():
    out_path = LONDON_DIR / name
    df.to_csv(out_path, index=False)
    print(f"  ✓ {name}: {len(df):,} rows → {out_path}")

# Step 5: quick summary 

print("\n" + "=" * 60)
print("  DONE")
print("=" * 60)
print(f"\nRaw files:      {RAW_DIR}")
print(f"London files:   {LONDON_DIR}\n")

if "collision_year" in london_collisions.columns:
    print("Collisions per year (London):")
    for year, n in london_collisions["collision_year"].value_counts().sort_index().items():
        print(f"  {year}: {n:>7,}")

if "accident_severity" in london_collisions.columns:
    print("\nSeverity breakdown (London):")
    severity_map = {1: "Fatal", 2: "Serious", 3: "Slight"}
    for code, n in london_collisions["accident_severity"].value_counts().sort_index().items():
        print(f"  {severity_map.get(code, f'Code {code}'):8s}: {n:>7,}")
    print(f"  {'TOTAL':8s}: {len(london_collisions):>7,}")
