"""
SHAP explainability: global (RQ2) and ward-disaggregated (RQ3)
===============================================================
* SHAP values from the tuned XGBoost model on the held-out test set.
* One-hot dummy columns are summed back to their original variable, so results
  are reported at variable level (as described in the Methodology).
* Focus on the Fatal and Serious classes.
* Ward results only for wards with >= MIN_N test collisions.
* Inner / Outer London comparison uses the ONS statistical definition of Inner
  London (14 boroughs), assigned through local_authority_ons_district.
* Ward-level SHAP is linked to the KDE ward density (RQ1 <-> RQ3).
"""
import json
import numpy as np, pandas as pd, pyogrio, shap, xgboost as xgb
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT_DIR = "output"
CLASS_ORDER = ["Fatal", "Serious", "Slight"]
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]   # same list as in 09

MIN_N = 20
INNER = {"E09000001", "E09000007", "E09000012", "E09000013", "E09000014", "E09000019", "E09000020",
         "E09000022", "E09000023", "E09000025", "E09000028", "E09000030", "E09000032", "E09000033"}

booster = xgb.Booster(); booster.load_model(f"{OUT_DIR}/xgb_model.json")
X = pd.read_csv(f"{OUT_DIR}/X_test.csv")
ids = pd.read_csv(f"{OUT_DIR}/id_test.csv")["collision_index"]
ytrue = pd.read_csv(f"{OUT_DIR}/y_test.csv")["severity_class"]
lookup = pd.read_csv(f"{OUT_DIR}/collision_ward_lookup.csv")

sv = shap.TreeExplainer(booster)(X).values          # (n, features, 3)  order Fatal, Serious, Slight
print("SHAP", sv.shape, flush=True)

def var_of(col): # Returns the original variable name for a one-hot encoded column. If the column is not one-hot encoded, it returns the column name itself.
    hits = [c for c in CATEGORICAL_COLS if col.startswith(c + "_")]
    return max(hits, key=len) if hits else col
var_map = pd.Series({c: var_of(c) for c in X.columns}) # Creates a mapping from each column in X to its original variable name, using the var_of function.
variables = list(dict.fromkeys(var_map.values))
agg = np.stack([sv[:, (var_map == v).values, :].sum(axis=1) for v in variables], axis=1)   # (n, vars, 3)
print(len(variables), "variables", flush=True)

# global SHAP importance (RQ2) which feature explains the most for each class, and overall (Fatal + Serious)
ci = {c: i for i, c in enumerate(CLASS_ORDER)}
glob = pd.DataFrame({c: np.abs(agg[:, :, ci[c]]).mean(0) for c in CLASS_ORDER}, index=variables) # Computes the mean absolute SHAP values for each variable and class for ranking purposes.
glob["fatal_serious_mean"] = glob[["Fatal", "Serious"]].mean(1)
for c in ["Fatal", "Serious"]:
    glob[f"rank_{c}"] = glob[c].rank(ascending=False).astype(int)
glob = glob.sort_values("fatal_serious_mean", ascending=False)
glob.to_csv(f"{OUT_DIR}/shap_global_variable_importance.csv")
print(glob.head(15).round(3).to_string(), flush=True)
# separate rankings: Fatal only and Serious only
for c in ["Fatal", "Serious"]:
    print(f"\nTop 15 variables for the {c} class:")
    print(glob[[c, f"rank_{c}"]].sort_values(c, ascending=False).head(15).round(3).to_string(), flush=True)

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
for ax, c, col in zip(axes, ["Fatal", "Serious"], ["#b03a2e", "#d68910"]):
    top = glob[c].sort_values(ascending=False).head(12)[::-1]
    ax.barh(top.index, top.values, color=col); ax.set_title(f"{c} class"); ax.set_xlabel("Mean |SHAP value|")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/shap_global_variable_importance.png", dpi=200); plt.close()

# direction tables: mean signed SHAP by value (Fatal & Serious) Is the effect of a variable value positive or negative for the class?
raw_cat = {}
for v in CATEGORICAL_COLS:
    cols = [c for c in X.columns if var_of(c) == v]
    raw_cat[v] = pd.Series(X[cols].values.argmax(1)).map(dict(enumerate([c[len(v) + 1:] for c in cols])))
rows = []
def add(var, label, mask):
    if mask.sum() >= 30: # Only include rows where the number of samples is at least 30 to ensure statistical reliability.
        for c in ["Fatal", "Serious"]:
            rows.append({"variable": var, "value": label, "n": int(mask.sum()), "class": c,
                         "mean_signed_shap": float(agg[mask, variables.index(var), ci[c]].mean())})
for v in CATEGORICAL_COLS:   # every categorical variable
    for lab in raw_cat[v].unique():
        add(v, lab, (raw_cat[v] == lab).values)
# numeric variables: groups follow two fixed rules (no hand-picked bins)
# Rule 1: a numeric variable with at most 12 different values in the test set: every value is one group.
# Rule 2: driver age and hour (many different values): five groups with about the same number of
#         test collisions (quintiles). Drivers aged 17 or under are shown as one separate group first,
#         and the quintiles are made from drivers aged 18 or over.
numeric_cols = [c for c in X.columns if var_of(c) == c]
for v in numeric_cols:
    if X[v].nunique() <= 12:
        for val in sorted(X[v].unique()):
            add(v, f"{val:g}", (X[v] == val).values)

def add_five_groups(var, base):
    xv = X[var].values
    assert (xv == np.round(xv)).all(), "whole numbers expected"
    s = np.sort(xv[base])
    edges = [s[int(np.ceil(q * len(s))) - 1] for q in (0.2, 0.4, 0.6, 0.8)]   # upper end of groups 1-4
    assert len(set(edges)) == 4, "two group edges are equal"
    lows = [s[0]] + [e + 1 for e in edges]
    highs = edges + [s[-1]]
    for lo, hi in zip(lows, highs):
        add(var, f"{lo:g}-{hi:g}", (base & (xv >= lo) & (xv <= hi)))

add("min_driver_age", "<=17", (X["min_driver_age"] <= 17).values)
add_five_groups("min_driver_age", (X["min_driver_age"] >= 18).values)
add_five_groups("hour", np.ones(len(X), dtype=bool))
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/shap_direction_tables.csv", index=False)

#  ward-disaggregated (RQ3)  which factors explain the most for each class in each ward?  (only wards with >= MIN_N test collisions)
t = pd.DataFrame({"collision_index": ids}).merge(lookup, on="collision_index", how="left")
dens = pd.read_csv(f"{OUT_DIR}/ward_ksi_density_stats.csv")[["ward_code", "ksi_density_mean"]]
lad = pyogrio.read_dataframe(f"{OUT_DIR}/london_collisions_points.gpkg", read_geometry=False)[["collision_index", "local_authority_ons_district"]]
t = t.merge(lad, on="collision_index", how="left")
t["inner"] = t["local_authority_ons_district"].isin(INNER)
print("unmatched to ward:", int(t.ward_code.isna().sum()), flush=True)


 # for each ward, compute the mean absolute SHAP values for each variable and class, and merge with the ward density statistics.
absagg = {c: pd.DataFrame(np.abs(agg[:, :, ci[c]]), columns=variables) for c in ["Fatal", "Serious"]}
ward_tabs = {}
for c in ["Fatal", "Serious"]:
    d = absagg[c].copy(); d["ward_code"] = t["ward_code"].values; d["ward_name"] = t["ward_name"].values #give the ward information too for each collision, for easier reading of the CSV output
    g = d.groupby(["ward_code", "ward_name"]); w = g.mean(); w["n_test_collisions"] = g.size() # aggregate by ward: mean absolute SHAP values for each variable, and count of test collisions in that ward
    w = w[w.n_test_collisions >= MIN_N].reset_index().merge(dens, on="ward_code", how="left")
    ward_tabs[c] = w
    w.to_csv(f"{OUT_DIR}/shap_ward_{c.lower()}_mean_abs.csv", index=False)
print("eligible wards (>=%d test collisions):" % MIN_N, len(ward_tabs["Serious"]), flush=True)

# Ward summary for ALL variables (ordered by global importance); no hand-picked subset.
summ = []
for c in ["Fatal", "Serious"]:
    w = ward_tabs[c]; V = w[variables]
    ranks = V.rank(axis=1, ascending=False)
    rho = [spearmanr(V.iloc[i].values, glob[c].reindex(variables).values)[0] for i in range(len(V))] # how well does the ward-level ranking of variables correlate with the global ranking for this class?
    top1 = V.idxmax(axis=1).value_counts().to_dict()
    summ.append({"class": c, "n_wards": len(w), "mean_spearman_ward_vs_global_ranking": float(np.nanmean(rho)),
                 "top1_variable_counts": top1})
    for v in glob[c].sort_values(ascending=False).index:
        s = V[v]
        summ[-1].setdefault("variables", {})[v] = {
            "global": float(glob.loc[v, c]), "ward_min": float(s.min()), "ward_p25": float(s.quantile(.25)),
            "ward_median": float(s.median()), "ward_p75": float(s.quantile(.75)), "ward_max": float(s.max()),
            "cv": float(s.std() / s.mean()), "median_rank": float(ranks[v].median()),
            "spearman_with_ksi_density": float(spearmanr(s, w["ksi_density_mean"], nan_policy="omit")[0]),
            "spearman_with_ward_mean_feature": (float(spearmanr(s, X.groupby(t["ward_code"].values)[v].mean().reindex(w["ward_code"]).values)[0])
                                                if v in X.columns else None)}
    hi = w["ksi_density_mean"] >= w["ksi_density_mean"].quantile(0.75)
    summ[-1]["high_density_quartile_vs_rest_ratio"] = {v: float(V.loc[hi, v].mean() / V.loc[~hi, v].mean()) for v in glob[c].sort_values(ascending=False).index}
    summ[-1]["n_high_density_wards"] = int(hi.sum())

# Inner vs Outer (collision level, Fatal & Serious)
io = {}
ok = t["local_authority_ons_district"].notna() & t["local_authority_ons_district"].str.startswith("E09").fillna(False) | (t["local_authority_ons_district"] == "EHEATHROW")
for c in ["Fatal", "Serious"]:
    a = absagg[c]
    io[c] = {v: {"inner": float(a.loc[ok & t.inner, v].mean()), "outer": float(a.loc[ok & ~t.inner, v].mean())}
             for v in glob[c].sort_values(ascending=False).index}
io["n_inner"] = int((ok & t.inner).sum()); io["n_outer"] = int((ok & ~t.inner).sum())

# Appendix table: one row per class and variable (all variables): ward summary + Inner/Outer comparison
app = []
for sm in summ:
    c = sm["class"]
    for v, d in sm["variables"].items():
        app.append({"class": c, "variable": v, "global_rank": int(glob.loc[v, f"rank_{c}"]),
                    "global_mean_abs_shap": d["global"], "ward_min": d["ward_min"], "ward_p25": d["ward_p25"],
                    "ward_median": d["ward_median"], "ward_p75": d["ward_p75"], "ward_max": d["ward_max"],
                    "cv": d["cv"], "median_rank_in_wards": d["median_rank"],
                    "spearman_with_ksi_density": d["spearman_with_ksi_density"],
                    "high_density_quartile_vs_rest_ratio": sm["high_density_quartile_vs_rest_ratio"][v],
                    "inner_mean_abs_shap": io[c][v]["inner"], "outer_mean_abs_shap": io[c][v]["outer"],
                    "inner_vs_outer_ratio": io[c][v]["inner"] / io[c][v]["outer"]})
pd.DataFrame(app).to_csv(f"{OUT_DIR}/shap_appendix_ward_inner_outer_table.csv", index=False)
json.dump({"ward_summary": summ, "inner_outer": io, "min_n": MIN_N,
           "n_test_unmatched": int(t.ward_code.isna().sum())}, open(f"{OUT_DIR}/shap_rq3_summary.json", "w"), indent=2, default=str)
print(json.dumps(io, indent=1)[:1800]); print("DONE", flush=True)
