# London Road Safety: Risk Mapping and Factor Analysis using ML

Code for the MSc Data Science & AI dissertation at Birkbeck, University of London.

The project uses STATS19 road collision data for Greater London (2021-2025) to look at where killed or seriously injured (KSI) collisions are concentrated and which factors are linked to how severe collisions are.

## Research questions

1. **RQ1: Where are the hotspots?** Kernel density estimation (KDE) of KSI collisions (Fatal and Serious), summarised by ward.
2. **RQ2: What is linked to severity?** An XGBoost model with three classes (Fatal, Serious, Slight), explained with SHAP.
3. **RQ3: Does this change across London?** SHAP results broken down by ward.
4. **RQ4: What can boroughs use?** Answered in the dissertation by interpreting RQ1 to RQ3. No separate code.

## Data

The data files are not included in this repository.

- **STATS19 collisions, casualties and vehicles, 2021-2025**: Department for Transport
- **Ward boundaries : Greater London Authority, London Datastore
- **Inner London definition**: Office for National Statistics (14 boroughs), assigned through the local authority code of each collision

Put the ward boundary file in a folder called `data`, next to the scripts.

## Scripts

Run the numbered scripts in order from the main folder. They write their results to `output/` (created by the scripts).

| Script | What it does |
|---|---|
| `01_download_stats19.py` | Downloads the STATS19 data and keeps the Greater London records |
| `02_merge_to_collision_level.py` | Merges the three files into one row per collision |
| `03_create_collision_points.py` | Creates the collision point layer |
| `04_prepare_wards.py` | Prepares the ward boundaries |
| `05_kde_hotspot_analysis.py` | Runs the KDE hotspot analysis |
| `06_export_kde_geotiff.py` | Exports the KDE surface as a GeoTIFF |
| `07_ward_zonal_stats.py` | Summarises the KDE surface by ward |
| `08_feature_engineering.py` | Builds the model variables |
| `09_encoding.py` | Train/test split, missing values and one-hot encoding |
| `10_build_ward_lookup.py` | Links each collision to its ward |
| `11_xgboost_model.py` | Tuning, final XGBoost model and logistic regression baseline (class weights) |
| `12_shap_analysis.py` | SHAP results: global, by ward, Inner and Outer London, direction tables |
| `13_sensitivity_no_manoeuvre.py` | Sensitivity checks: model without the vehicle manoeuvre variable, and comparison with SMOTE-NC |
| `15_monthly_collisions_plot.py` | Monthly collisions figure |
| `16_yearly_collisions_plot.py` | Yearly collisions figure |
| `17_shap_ward_maps.py` | Ward maps of KSI density and pedal cycle SHAP, and export for QGIS |

## Extra checks

Each folder has its own script. Run it from inside the folder, for example `cd ward_threshold_check` and then `python ward_threshold_check.py`. They read files from `../output`.

| Folder | What it checks |
|---|---|
| `bootstrap_ci` | Bootstrap 95% confidence intervals for the test-set results |
| `missing_value_check` | Three ways of handling missing driver age |
| `shap_threshold_check` | Effect of the limit of 30 collisions in the SHAP direction tables |
| `ward_threshold_check` | Effect of the limit of 20 test collisions per ward (limits 10, 20, 30, 50) |
| `ward_mix_check` | Whether ward-level SHAP of pedal cycles follows the local collision mix |

The main model handles class imbalance with class weights. SMOTE-NC is used only in the comparison in `13_sensitivity_no_manoeuvre.py`.

## How to run

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python 01_download_stats19.py


Then run the other scripts in order. The package versions in `requirements.txt` are the ones used for the results.

