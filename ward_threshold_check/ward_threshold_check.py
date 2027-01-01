"""
Check: does the 20-collision limit for wards (MIN_N in 12_shap_analysis.py) matter?
The ward-level SHAP results in 12 use only wards with at least MIN_N = 20 test
collisions. Here the same ward summary is repeated for limits of 10, 20, 30 and 50:
  - how many wards are kept and how many test collisions they hold,
  - the average Spearman correlation between a ward's variable ranking and the
    global ranking,
  - which variable is first in most wards,
  - for the ten leading variables of each class (same rule as Table 9):
    variation between wards (CV), Spearman correlation with ward KSI density, and
    the ratio of the mean SHAP value in the 25% densest wards to the other wards.
For the limit of 20 the results are compared with output/shap_rq3_summary.json
(written by 12) to make sure this script gives the same numbers.
"""
import json
import numpy as np, pandas as pd, shap, xgboost as xgb
from scipy.stats import spearmanr

OUT_DIR = "../output"
CLASS_ORDER = ["Fatal", "Serious", "Slight"]
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]   # same list as in 09 and 12
LIMITS = [10, 20, 30, 50]

booster = xgb.Booster(); booster.load_model(f"{OUT_DIR}/xgb_model.json")
X = pd.read_csv(f"{OUT_DIR}/X_test.csv")
ids = pd.read_csv(f"{OUT_DIR}/id_test.csv")["collision_index"]
lookup = pd.read_csv(f"{OUT_DIR}/collision_ward_lookup.csv")
dens = pd.read_csv(f"{OUT_DIR}/ward_ksi_density_stats.csv")[["ward_code", "ksi_density_mean"]]
sv = shap.TreeExplainer(booster)(X).values          # (n, features, 3)  order Fatal, Serious, Slight
print("SHAP", sv.shape, flush=True)

def var_of(col):
    hits = [c for c in CATEGORICAL_COLS if col.startswith(c + "_")]
    return max(hits, key=len) if hits else col
var_map = pd.Series({c: var_of(c) for c in X.columns})
variables = list(dict.fromkeys(var_map.values))
agg = np.stack([sv[:, (var_map == v).values, :].sum(axis=1) for v in variables], axis=1)   # (n, vars, 3)
ci = {c: i for i, c in enumerate(CLASS_ORDER)}
glob = pd.DataFrame({c: np.abs(agg[:, :, ci[c]]).mean(0) for c in ["Fatal", "Serious"]}, index=variables)

t = pd.DataFrame({"collision_index": ids}).merge(lookup, on="collision_index", how="left")
n_linked = int(t["ward_code"].notna().sum())

def ward_means(c):
    d = pd.DataFrame(np.abs(agg[:, :, ci[c]]), columns=variables)
    d["ward_code"] = t["ward_code"].values
    g = d.groupby("ward_code")
    w = g.mean(); w["n_test_collisions"] = g.size()
    return w.reset_index().merge(dens, on="ward_code", how="left")
all_wards = {c: ward_means(c) for c in ["Fatal", "Serious"]}

def summarise(c, limit):
    w = all_wards[c]; w = w[w.n_test_collisions >= limit]; V = w[variables]
    g_vec = glob[c].reindex(variables).values
    rho = [spearmanr(V.iloc[i].values, g_vec)[0] for i in range(len(V))]
    leading = glob[c].sort_values(ascending=False).head(10).index
    hi = w["ksi_density_mean"] >= w["ksi_density_mean"].quantile(0.75)
    out = {"class": c, "limit": limit, "n_wards": len(w),
           "share_of_linked_test_collisions": float(w.n_test_collisions.sum() / n_linked),
           "mean_spearman_ward_vs_global_ranking": float(np.nanmean(rho)),
           "top1_variable_counts": V.idxmax(axis=1).value_counts().to_dict(), "variables": {}}
    for v in leading:
        s = V[v]
        out["variables"][v] = {
            "cv": float(s.std() / s.mean()),
            "spearman_with_ksi_density": float(spearmanr(s, w["ksi_density_mean"], nan_policy="omit")[0]),
            "high_density_quartile_vs_rest_ratio": float(V.loc[hi, v].mean() / V.loc[~hi, v].mean())}
    return out

results = [summarise(c, lim) for lim in LIMITS for c in ["Fatal", "Serious"]]

# ---- same numbers as in 12 for the limit of 20?
try:
    ref = {s["class"]: s for s in json.load(open(f"{OUT_DIR}/shap_rq3_summary.json"))["ward_summary"]}
    same = True
    for r in [r for r in results if r["limit"] == 20]:
        a = ref[r["class"]]
        same &= a["n_wards"] == r["n_wards"]
        same &= abs(a["mean_spearman_ward_vs_global_ranking"] - r["mean_spearman_ward_vs_global_ranking"]) < 1e-6
        for v, d in r["variables"].items():
            same &= abs(a["variables"][v]["cv"] - d["cv"]) < 1e-6
            same &= abs(a["variables"][v]["spearman_with_ksi_density"] - d["spearman_with_ksi_density"]) < 1e-6
            same &= abs(a["high_density_quartile_vs_rest_ratio"][v] - d["high_density_quartile_vs_rest_ratio"]) < 1e-6
    print("\nLimit 20 gives the same numbers as 12_shap_analysis.py:", bool(same), flush=True)
except FileNotFoundError:
    print("\n(shap_rq3_summary.json not found, comparison with 12 skipped)")

# ---- print and save
rows = []
for r in results:
    for v, d in r["variables"].items():
        rows.append({"limit": r["limit"], "class": r["class"], "variable": v, **d})
pd.DataFrame(rows).to_csv("ward_threshold_check_leading_variables.csv", index=False)
json.dump(results, open("ward_threshold_check.json", "w"), indent=2, default=str)

print("\nWards kept for each limit")
for r in results:
    print(f"  {r['class']:8s} limit {r['limit']:2d}: {r['n_wards']:3d} wards, "
          f"{100 * r['share_of_linked_test_collisions']:.1f}% of linked test collisions, "
          f"mean Spearman vs global {r['mean_spearman_ward_vs_global_ranking']:.3f}, "
          f"top variable {dict(list(r['top1_variable_counts'].items())[:3])}")
for c in ["Fatal", "Serious"]:
    print(f"\n{c}: Spearman with KSI density / CV / density-quartile ratio (leading variables)")
    tab = pd.DataFrame(rows)
    tab = tab[tab["class"] == c]
    for col in ["spearman_with_ksi_density", "cv", "high_density_quartile_vs_rest_ratio"]:
        print(f"  {col}")
        print(tab.pivot(index="variable", columns="limit", values=col).round(2).to_string())
print("\nSaved: ward_threshold_check.json, ward_threshold_check_leading_variables.csv")
