"""
Sensitivity analyses (two parts)
================================
Part 1 - model WITHOUT main_vehicle_manoeuvre.
  main_vehicle_manoeuvre is missing for 35.3% of collisions and the missing
  category is almost never fatal (see Results). This part refits the tuned XGBoost
  model without that variable (same split, class weights, parameters) to check how
  much performance and the SHAP variable ranking depend on it.
Part 2 - how the class imbalance is handled.
  Same split, same tuned XGBoost parameters (those chosen for the main
  class-weight model) and the same test set, with three ways of handling the
  imbalance in the training data: class weights (main model), SMOTE-NC, and no
  handling at all. The parameters were tuned for the class-weight model and are not
  re-tuned for the other two, so the comparison slightly favours the main model.
  Output: output/sensitivity_imbalance_handling.json and output/imbalance_comparison_table.csv
"""
import json, numpy as np, pandas as pd, shap, xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_recall_fscore_support
from imblearn.over_sampling import SMOTENC

OUT_DIR = "output"
CLASS_ORDER = ["Fatal", "Serious", "Slight"]
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]   # same list as in 09


def class_weights(y, power=1.0):
    """Weight of class c = (n / (3 * n_c)) ** power. power=1 is the usual 'balanced'
    weighting, power=0.5 is the softer square-root version. One weight per row."""
    counts = y.value_counts()
    return y.map((len(y) / (3 * counts)) ** power).values.astype("float64")

X_train = pd.read_csv(f"{OUT_DIR}/X_train.csv")               # files written by 09
y_train = pd.read_csv(f"{OUT_DIR}/y_train.csv")["severity_class"]
X_test = pd.read_csv(f"{OUT_DIR}/X_test.csv")
y_test = pd.read_csv(f"{OUT_DIR}/y_test.csv")["severity_class"]

# Part 1 works without the manoeuvre variable: drop its one-hot columns
keep = [c for c in X_train.columns if not c.startswith("main_vehicle_manoeuvre_")]
X_train, X_test = X_train[keep], X_test[keep]
mm = json.load(open(f"{OUT_DIR}/model_evaluation_metrics.json")); power = mm["best_weight_power"]
Xr, w = X_train, class_weights(y_train, power); yr = y_train
Xte = X_test
le = LabelEncoder().fit(CLASS_ORDER)
best = mm["best_params"]
m = xgb.XGBClassifier(objective="multi:softprob", num_class=3, subsample=0.8, colsample_bytree=0.8,
                      eval_metric="mlogloss", random_state=42, n_jobs=-1, **best).fit(Xr.astype("float32"), le.transform(yr), sample_weight=w)
p = m.predict_proba(Xte.astype("float32")); yte = le.transform(y_test); pred = p.argmax(1)
pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, labels=[0, 1, 2], zero_division=0)
res = {"accuracy": accuracy_score(yte, pred), "macro_auc_ovr": roc_auc_score(yte, p, multi_class="ovr", average="macro"),
       "auc_per_class": {c: roc_auc_score((yte == i).astype(int), p[:, i]) for i, c in enumerate(CLASS_ORDER)},
       "macro_f1": float(f1.mean()), "precision": dict(zip(CLASS_ORDER, pr.tolist())), "recall": dict(zip(CLASS_ORDER, rc.tolist())),
       "f1": dict(zip(CLASS_ORDER, f1.tolist()))}
sv = shap.TreeExplainer(m.get_booster())(Xte.astype("float32")).values
def var_of(col):
    hits = [c for c in CATEGORICAL_COLS if col.startswith(c + "_")]
    return max(hits, key=len) if hits else col
vm = pd.Series({c: var_of(c) for c in Xte.columns}); vs = list(dict.fromkeys(vm.values))
agg = np.stack([sv[:, (vm == v).values, :].sum(1) for v in vs], axis=1)
g = pd.DataFrame({c: np.abs(agg[:, :, i]).mean(0) for i, c in enumerate(CLASS_ORDER)}, index=vs)
g.to_csv(f"{OUT_DIR}/shap_global_variable_importance_no_manoeuvre.csv")
res["top8_fatal"] = g["Fatal"].sort_values(ascending=False).head(8).round(4).to_dict()
res["top8_serious"] = g["Serious"].sort_values(ascending=False).head(8).round(4).to_dict()
json.dump(res, open(f"{OUT_DIR}/sensitivity_no_manoeuvre.json", "w"), indent=2)
print(json.dumps(res, indent=1)); print("DONE")


# =====================================================================
# Part 2. Imbalance handling: class weights vs SMOTE-NC vs no handling
# =====================================================================
from sklearn.metrics import confusion_matrix
X_cw = pd.read_csv(f"{OUT_DIR}/X_train.csv")        # all columns again (part 1 dropped the manoeuvre columns)
X_test = pd.read_csv(f"{OUT_DIR}/X_test.csv")
w_cw = class_weights(y_train, power)                                  # original rows + class weights
X_te = X_test.astype("float32")
X_cw = X_cw.astype("float32")

# SMOTE-NC works on the columns before one-hot encoding (X_train_raw.csv from 09)
raw = pd.read_csv(f"{OUT_DIR}/X_train_raw.csv", dtype={c: str for c in CATEGORICAL_COLS}, keep_default_na=False)
bool_cols = [c for c in raw.columns if c.startswith("any_")]           # the True/False variables
numeric_cols = [c for c in raw.columns if c not in CATEGORICAL_COLS + bool_cols]
whole_number_cols = [c for c in numeric_cols if (raw[c] % 1 == 0).all()]   # counts, hour, age ...
is_categorical = [c in CATEGORICAL_COLS + bool_cols for c in raw.columns]
Xr, yr = SMOTENC(categorical_features=is_categorical, random_state=42).fit_resample(raw, y_train)
for c in whole_number_cols:
    Xr[c] = Xr[c].astype(float).round().clip(raw[c].min(), raw[c].max())
Xr = pd.get_dummies(Xr, columns=CATEGORICAL_COLS)
yr = pd.Series(yr, name="severity_class")
Xr = Xr.reindex(columns=X_cw.columns, fill_value=0).astype("float32")   # same columns, same order
y_te = le.transform(y_test)
counts = y_train.value_counts()


def fit_and_score(X, y, weights=None):
    mdl = xgb.XGBClassifier(objective="multi:softprob", num_class=3, subsample=0.8, colsample_bytree=0.8,
                            eval_metric="mlogloss", random_state=42, n_jobs=-1, **best)
    mdl.fit(X, le.transform(y), sample_weight=weights)
    p = mdl.predict_proba(X_te); pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y_te, pred, labels=[0, 1, 2], zero_division=0)
    return {"accuracy": accuracy_score(y_te, pred),
            "macro_auc_ovr": roc_auc_score(y_te, p, multi_class="ovr", average="macro"),
            "auc_per_class": {c: roc_auc_score((y_te == i).astype(int), p[:, i]) for i, c in enumerate(CLASS_ORDER)},
            "precision": dict(zip(CLASS_ORDER, pr.tolist())), "recall": dict(zip(CLASS_ORDER, rc.tolist())),
            "f1": dict(zip(CLASS_ORDER, f1.tolist())), "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion_matrix(y_te, pred, labels=[0, 1, 2]).tolist()}


variants = {
    "Class weights (main model)": fit_and_score(X_cw, y_train, w_cw),
    "SMOTE-NC": fit_and_score(Xr, yr),
    "No handling": fit_and_score(X_cw, y_train),
}
ref = mm["xgboost"]
out = {"weight_power_main_model": power, "train_counts": counts.to_dict(), "variants": variants,
       "check_main_model_vs_script_11": {"macro_auc_script_11": ref["macro_auc_ovr"],
                                         "macro_auc_this_run": variants["Class weights (main model)"]["macro_auc_ovr"]}}
json.dump(out, open(f"{OUT_DIR}/sensitivity_imbalance_handling.json", "w"), indent=2)
# One row per method, for the comparison table in the report (Section 6.2)
rows = []
for k, r in variants.items():
    cm = np.array(r["confusion_matrix"])
    rows.append({"Method": k, "Macro AUC": round(r["macro_auc_ovr"], 3), "Macro F1": round(r["macro_f1"], 3),
                 "Serious recall (%)": round(100 * r["recall"]["Serious"], 1),
                 "Fatal recall (%)": round(100 * r["recall"]["Fatal"], 1),
                 "Fatal precision (%)": round(100 * r["precision"]["Fatal"], 1),
                 "Collisions predicted Fatal": int(cm[:, 0].sum())})
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/imbalance_comparison_table.csv", index=False)

print(f"\n{'variant':30s} acc    macroAUC  AUC_F/S/Sl           macroF1  recall F/S/Sl        Fatal P")
for k, r in variants.items():
    a = r["auc_per_class"]; rc = r["recall"]
    print(f"{k:30s} {r['accuracy']:.3f}  {r['macro_auc_ovr']:.3f}    {a['Fatal']:.3f}/{a['Serious']:.3f}/{a['Slight']:.3f}   "
          f"{r['macro_f1']:.3f}    {rc['Fatal']:.3f}/{rc['Serious']:.3f}/{rc['Slight']:.3f}   {r['precision']['Fatal']:.3f}")
print("DONE")
