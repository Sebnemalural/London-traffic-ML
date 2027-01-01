"""
Check: does the 30-collision limit in the SHAP direction tables matter?
Run from inside this folder:  python shap_threshold_check.py
Reads ../output/xgb_model.json and ../output/X_test.csv (written by 11).
Nothing else is changed. Results are written into this folder only.

Idea: the mean signed SHAP value of a group (for example speed_limit = 60) does
not depend on the limit. The limit only decides which groups are shown. So the
check asks two things:
  1. How many groups are shown with a limit of 20, 30 and 50?
  2. For the groups that depend on the limit (20 to 49 collisions), is the sign
     of the mean clear? The 95% interval is mean +/- 1.96 * standard error
     (an approximate interval); the sign is clear if the interval excludes zero.
The groups are the same as in 12_shap_analysis.py (direction tables).
"""
import json
import numpy as np, pandas as pd, shap, xgboost as xgb

OUT_DIR = "../output"
CLASS_ORDER = ["Fatal", "Serious", "Slight"]
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]   # same list as in 09 and 12
LIMITS = [20, 30, 50]

booster = xgb.Booster(); booster.load_model(f"{OUT_DIR}/xgb_model.json")
X = pd.read_csv(f"{OUT_DIR}/X_test.csv")
sv = shap.TreeExplainer(booster)(X).values          # (n, features, 3)  order Fatal, Serious, Slight
print("SHAP", sv.shape, flush=True)

def var_of(col):
    hits = [c for c in CATEGORICAL_COLS if col.startswith(c + "_")]
    return max(hits, key=len) if hits else col
var_map = pd.Series({c: var_of(c) for c in X.columns})
variables = list(dict.fromkeys(var_map.values))
agg = np.stack([sv[:, (var_map == v).values, :].sum(axis=1) for v in variables], axis=1)   # (n, vars, 3)
ci = {c: i for i, c in enumerate(CLASS_ORDER)}

# ---------------- groups (same as the direction tables in 12, but every group with n >= 2 is kept)
raw_cat = {}
for v in CATEGORICAL_COLS:
    cols = [c for c in X.columns if var_of(c) == v]
    raw_cat[v] = pd.Series(X[cols].values.argmax(1)).map(dict(enumerate([c[len(v) + 1:] for c in cols])))
rows = []
def add(var, label, mask):
    n = int(mask.sum())
    if n >= 2:
        for c in ["Fatal", "Serious"]:
            vals = agg[mask, variables.index(var), ci[c]]
            mean = float(vals.mean()); se = float(vals.std(ddof=1) / np.sqrt(n))
            lo, hi = mean - 1.96 * se, mean + 1.96 * se
            rows.append({"variable": var, "value": label, "n": n, "class": c,
                         "mean_signed_shap": mean, "ci_low": lo, "ci_high": hi,
                         "sign_clear": bool(lo > 0 or hi < 0)})
for v in CATEGORICAL_COLS:   # every categorical variable
    for lab in raw_cat[v].unique():
        add(v, lab, (raw_cat[v] == lab).values)
# ---- numeric variables: groups follow two fixed rules (no hand-picked bins)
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
df = pd.DataFrame(rows).sort_values(["variable", "value", "class"])
df.to_csv("shap_threshold_check_all_groups.csv", index=False)

# ---------------- what changes with the limit?
summary = {}
print("\nGroups shown for each limit (a group = one variable value, two classes):")
for lim in LIMITS:
    sub = df[df["n"] >= lim]
    summary[str(lim)] = {"groups_shown": int(sub.groupby(["variable", "value"]).ngroups),
                         "rows_shown": int(len(sub)),
                         "rows_with_unclear_sign": int((~sub["sign_clear"]).sum())}
    print(f"  limit {lim}: {summary[str(lim)]['groups_shown']} groups, "
          f"{summary[str(lim)]['rows_shown']} rows, "
          f"{summary[str(lim)]['rows_with_unclear_sign']} rows with unclear sign", flush=True)

mid = df[(df["n"] >= 20) & (df["n"] < 50)].round(3)
print(f"\nRows that depend on the limit (20 to 49 collisions): {len(mid)}")
if len(mid):
    print(mid[["variable", "value", "n", "class", "mean_signed_shap", "ci_low", "ci_high", "sign_clear"]].to_string(index=False), flush=True)
mid.to_csv("shap_threshold_check_20_to_49.csv", index=False)
summary["rows_20_to_49"] = int(len(mid))
summary["rows_20_to_49_with_unclear_sign"] = int((~mid["sign_clear"]).sum())
summary["note"] = ("The mean SHAP value of a group is the same for every limit; "
                   "the limit only decides which groups are shown. The interval is approximate (normal).")
json.dump(summary, open("shap_threshold_check.json", "w"), indent=2)
print("\nSaved: shap_threshold_check_all_groups.csv, shap_threshold_check_20_to_49.csv, shap_threshold_check.json")
