"""
Check: does the ward-level SHAP value mostly follow the local collision mix?
For the Serious class, each ward's mean absolute SHAP value of a variable is compared
with the ward's average value of that variable in its test collisions
(for example, the average number of pedal cycles per collision).
Variables: those in the top 10 of the Serious class (same rule as Table 9) that are numeric or
yes/no variables. Categorical variables are left out because an average of their codes has no meaning.
Wards: the same wards as in the ward analysis (at least 20 test collisions).
Result: Pearson and Spearman correlation across wards.

Input : output/shap_global_variable_importance.csv, output/shap_ward_serious_mean_abs.csv,
        output/london_collisions_model_ready.csv, output/id_test.csv, output/collision_ward_lookup.csv
Output: ward_mix_check.csv
"""
import pandas as pd

OUT_DIR = "../output"
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]

glob = pd.read_csv(f"{OUT_DIR}/shap_global_variable_importance.csv", index_col=0)
top10 = glob["Serious"].sort_values(ascending=False).head(10).index
variables = [v for v in top10 if v not in CATEGORICAL_COLS]
print("Top 10 variables of the Serious class:", ", ".join(top10))
print("Used (not categorical):", ", ".join(variables))

ids = pd.read_csv(f"{OUT_DIR}/id_test.csv")[["collision_index"]]
model_ready = pd.read_csv(f"{OUT_DIR}/london_collisions_model_ready.csv", usecols=["collision_index"] + variables)
lookup = pd.read_csv(f"{OUT_DIR}/collision_ward_lookup.csv")[["collision_index", "ward_code"]]
t = ids.merge(model_ready, on="collision_index", how="left").merge(lookup, on="collision_index", how="left")
t = t.dropna(subset=["ward_code"])
t[variables] = t[variables].astype(float)
mix = t.groupby("ward_code")[variables].mean()

shap_ward = pd.read_csv(f"{OUT_DIR}/shap_ward_serious_mean_abs.csv").set_index("ward_code")
wards = shap_ward.index.intersection(mix.index)
print(f"{len(wards)} wards")

rows = []
for v in variables:
    a, b = mix.loc[wards, v], shap_ward.loc[wards, v]
    rows.append({"variable": v, "pearson": a.corr(b), "spearman": a.corr(b, method="spearman")})
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))
res.to_csv("ward_mix_check.csv", index=False)
print("Saved: ward_mix_check.csv")
