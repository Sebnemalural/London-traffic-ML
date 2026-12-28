# London Road Safety: Risk Mapping and Factor Analysis using ML

Code for my MSc Data Science & AI dissertation at Birkbeck, University of London.

The project uses STATS19 road collision data for London (2020-2024) to look at where serious collisions happen and which factors are linked to how severe they are.

## Research questions

1. **Where are the hotspots?** Kernel density estimation (KDE) of fatal and serious collisions.
2. **What is linked to severity?** An XGBoost model with three classes (Fatal, Serious, Slight), explained with SHAP.
3. **Does this change across London?** SHAP results broken down by ward.

## Data

The data files are not included in this repository.

- **STATS19 collisions, casualties and vehicles, 2020-2024**: Department for Transport
- **Ward boundaries, 2018**: Greater London Authority, London Datastore

The ward boundaries are from 2018, so they do not fully match the collision years.

## Scripts

The scripts are numbered in the order they should be run.

| Script | What it does |
|---|---|
| `01_download_stats19.py` | Downloads the STATS19 data |
| `02_merge_to_collision_level.py` | Merges the three files into one row per collision |
| `03_create_collision_points.py` | Creates the collision point layer |
| `04_prepare_wards.py` | Prepares the ward boundaries |
| `05_kde_hotspot_analysis.py` | Runs the KDE hotspot analysis |
| `06_export_kde_geotiff.py` | Exports the KDE surface as a GeoTIFF |
| `07_ward_zonal_stats.py` | Summarises the KDE surface by ward |
| `08_feature_engineering.py` | Builds the model features |
| `09_encoding.py` | Encodes the features for modelling |
| `10_build_ward_lookup.py` | Links collisions to wards |
| `11_xgboost_model.py` | Trains the XGBoost severity model |
| `12_shap_analysis.py` | Explains the model with SHAP |
| `13_sensitivity_no_manoeuvre.py` | Repeats the model without the vehicle manoeuvre feature |
| `14_spatial_cv.py` | Runs spatial cross-validation |

The main model handles class imbalance with class weights. The scripts in `output/smote_version/scripts/` use SMOTE-NC instead, as a comparison.

## How to run

```
python -m venv .venv
.venv\Scripts\activate
pip install numpy pandas geopandas scikit-learn imbalanced-learn xgboost shap
python 01_download_stats19.py
```

Then run the other scripts in order. Some of them may need extra packages.

## Author

Sebnem
