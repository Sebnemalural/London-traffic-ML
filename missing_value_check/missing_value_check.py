"""
Sensitivity check: how the missing values of min_driver_age are handled
=======================================================================
Not part of the main pipeline. The main model fills min_driver_age (7.1% missing) with the
median of the TRAIN set. This check refits the final model in three ways:
  A. median of the train set (as in the main model)
  B. left as NaN (XGBoost handles missing values itself)
  C. median + a 0/1 column that marks the missing rows
Same split, one-hot encoding, class weights and tuned parameters as 09 and 11.
Only the test set is used to compare the three versions.
Run it from inside this folder (it reads the files in ../output).
Output: missing_value_check.json (in this folder)
"""
import json
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_recall_fscore_support

OUT_DIR = "../output"
CLASS_ORDER = ["Fatal", "Serious", "Slight"]
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]
mm = json.load(open(f"{OUT_DIR}/model_evaluation_metrics.json"))
best, power = mm["best_params"], mm["best_weight_power"]
le = LabelEncoder().fit(CLASS_ORDER)

df = pd.read_csv(f"{OUT_DIR}/london_collisions_model_ready.csv", low_memory=False)
ids = df["collision_index"]; y = df["severity_class"]
X = df.drop(columns=["severity_class", "collision_index"])
bool_cols = [c for c in X.columns if X[c].dtype == bool]
X[bool_cols] = X[bool_cols].astype(int)
numeric_cols = [c for c in X.columns if c not in CATEGORICAL_COLS + bool_cols]
for c in CATEGORICAL_COLS:
    X[c] = X[c].fillna("Unknown").astype(str)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print({c: int(X_train[c].isna().sum()) for c in numeric_cols if X_train[c].isna().any()}, "missing in train")

counts = y_train.value_counts()
w = y_train.map((len(y_train) / (3 * counts)) ** power).values.astype("float64")
yt, ye = le.transform(y_train), le.transform(y_test)


def prepare(version):
    tr, te = X_train.copy(), X_test.copy()
    med = tr[numeric_cols].median()
    if version in ("A", "C"):
        if version == "C":
            tr["min_driver_age_missing"] = tr["min_driver_age"].isna().astype(int)
            te["min_driver_age_missing"] = te["min_driver_age"].isna().astype(int)
        tr[numeric_cols] = tr[numeric_cols].fillna(med)
        te[numeric_cols] = te[numeric_cols].fillna(med)
    tr_enc = pd.get_dummies(tr, columns=CATEGORICAL_COLS)
    te_enc = pd.get_dummies(te, columns=CATEGORICAL_COLS).reindex(columns=tr_enc.columns, fill_value=0)
    return tr_enc.astype("float32"), te_enc.astype("float32")


results = {}
for version, label in [("A", "median (main model)"), ("B", "left as NaN"), ("C", "median + missing marker")]:
    Xtr, Xte = prepare(version)
    m = xgb.XGBClassifier(objective="multi:softprob", num_class=3, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="mlogloss", random_state=42, n_jobs=-1, **best).fit(Xtr, yt, sample_weight=w)
    p = m.predict_proba(Xte); pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(ye, pred, labels=[0, 1, 2], zero_division=0)
    results[version] = {"label": label, "n_features": Xtr.shape[1], "accuracy": accuracy_score(ye, pred),
        "macro_auc": roc_auc_score(ye, p, multi_class="ovr", average="macro"),
        "auc_per_class": {c: roc_auc_score((ye == i).astype(int), p[:, i]) for i, c in enumerate(CLASS_ORDER)},
        "macro_f1": float(f1.mean()), "recall": dict(zip(CLASS_ORDER, rc.tolist())), "precision": dict(zip(CLASS_ORDER, pr.tolist()))}
    r = results[version]
    print(f"{version} {label:26s} AUC={r['macro_auc']:.4f} F1={r['macro_f1']:.4f} acc={r['accuracy']:.3f} "
          f"AUC F/S/Sl={r['auc_per_class']['Fatal']:.3f}/{r['auc_per_class']['Serious']:.3f}/{r['auc_per_class']['Slight']:.3f} "
          f"recall F/S={rc[0]:.3f}/{rc[1]:.3f} precF={pr[0]:.3f}", flush=True)
    json.dump(results, open("missing_value_check.json", "w"), indent=2)
print("DONE")
