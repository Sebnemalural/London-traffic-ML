"""
Borough-blocked (spatial) cross-validation
==========================================
Complements the random stratified CV used for tuning. Training-set collisions are
grouped by London borough (local_authority_ons_district); each fold holds out whole
boroughs, so validation collisions are never neighbours of training collisions from
the same borough. Class weights (computed on each fold's training part) + encoding are used, as in the main model.
Heathrow (EHEATHROW) is assigned to Hillingdon; 3 collisions with non-London codes go
to their own group. Final tuned parameters are used.
"""
import json, numpy as np, pandas as pd, pyogrio, xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support
OUT_DIR = "output"
CLASS_ORDER = ["Fatal", "Serious", "Slight"]


def class_weights(y, power=1.0):
    """Weight of class c = (n / (3 * n_c)) ** power. power=1 is the usual 'balanced'
    weighting, power=0.5 is the softer square-root version. One weight per row."""
    counts = y.value_counts()
    return y.map((len(y) / (3 * counts)) ** power).values.astype("float64")

Xt = pd.read_csv(f"{OUT_DIR}/X_train.csv")                    # files written by 09
yt = pd.read_csv(f"{OUT_DIR}/y_train.csv")["severity_class"]
id_train = pd.read_csv(f"{OUT_DIR}/id_train.csv")["collision_index"]
lad = pyogrio.read_dataframe(f"{OUT_DIR}/london_collisions_points.gpkg", read_geometry=False)[["collision_index", "local_authority_ons_district"]]
g = pd.DataFrame({"collision_index": id_train.values}).merge(lad, on="collision_index", how="left")["local_authority_ons_district"]
g = g.replace({"EHEATHROW": "E09000017"}).fillna("none")
groups = g.values
print("groups:", pd.Series(groups).nunique(), flush=True)
le = LabelEncoder().fit(CLASS_ORDER)
mm = json.load(open(f"{OUT_DIR}/model_evaluation_metrics.json")); best = mm["best_params"]; power = mm["best_weight_power"]
rows = []
for k, (tr, va) in enumerate(GroupKFold(n_splits=5).split(Xt, yt, groups), 1):
    Xr = Xt.iloc[tr]
    Xr = Xr.loc[:, (Xr != 0).any()]              # a category that does not occur in this training part cannot be learned
    w = class_weights(yt.iloc[tr], power); yr = yt.iloc[tr]
    Xva = Xt.iloc[va][Xr.columns]
    m = xgb.XGBClassifier(objective="multi:softprob", num_class=3, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="mlogloss", random_state=42, n_jobs=-1, **best).fit(Xr.astype("float32"), le.transform(yr), sample_weight=w)
    p = m.predict_proba(Xva.astype("float32")); yv = le.transform(yt.iloc[va])
    ok = len(set(yv)) == 3
    pr_, rc_, _, _ = precision_recall_fscore_support(yv, p.argmax(1), labels=[0, 1, 2], zero_division=0)
    row = {"fold": k, "n_val": len(va), "n_boroughs_val": int(pd.Series(groups[va]).nunique()),
           "macro_auc": float(roc_auc_score(yv, p, multi_class="ovr", average="macro")) if ok else None,
           "macro_f1": float(f1_score(yv, p.argmax(1), average="macro")),
           "recall": dict(zip(CLASS_ORDER, rc_.tolist())), "precision": dict(zip(CLASS_ORDER, pr_.tolist()))}
    rows.append(row); print(row, flush=True)
res = {"folds": rows, "macro_auc_mean": float(np.mean([r["macro_auc"] for r in rows])),
       "macro_auc_std": float(np.std([r["macro_auc"] for r in rows])),
       "macro_f1_mean": float(np.mean([r["macro_f1"] for r in rows])),
       "recall_mean": {c: float(np.mean([r["recall"][c] for r in rows])) for c in CLASS_ORDER}}
json.dump(res, open(f"{OUT_DIR}/cv_spatial_borough_metrics.json", "w"), indent=2); print("DONE", res, flush=True)
