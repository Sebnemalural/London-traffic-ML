"""
XGBoost with class weights: tuning (5-fold CV), final model, baseline, test metrics
The class imbalance is handled with class weights (no resampling), so the CV folds
are simply stratified cuts of the real training rows and there is no leakage risk.
1. Candidates = 6 tree configurations x 2 weight strengths (power 1.0 = 'balanced',
   power 0.5 = square-root weights), compared with stratified 5-fold CV on the
   training set only. The test set is not used for any choice.
2. Selection rule, fixed before looking at the results: highest mean CV macro AUC
   among candidates whose mean CV Serious recall is at least 0.50. (If no
   candidate reaches 0.50, the one with the highest Serious recall is taken.)
   Fatal recall is reported but not constrained (only 381 Fatal training rows).
3. The chosen candidate is refit on the full training set and scored once on the
   test set. A class-weighted multinomial logistic regression is the baseline.
The train/test data (already split, filled and one-hot encoded) is read from the files written by 09.
"""
import json, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, f1_score, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
import xgboost as xgb

OUT_DIR = "output"
CLASS_ORDER = ["Fatal", "Serious", "Slight"]


def class_weights(y, power=1.0):
    """Weight of class c = (n / (3 * n_c)) ** power. power=1 is the usual 'balanced'
    weighting, power=0.5 is the softer square-root version. One weight per row."""
    counts = y.value_counts()
    return y.map((len(y) / (3 * counts)) ** power).values.astype("float64") # Writes own weights for each row based on class counts and the specified power.

le = LabelEncoder().fit(CLASS_ORDER)          # Fatal=0, Serious=1, Slight=2
BASE = dict(objective="multi:softprob", num_class=3, subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=42, n_jobs=-1)
TREES = {
    "A depth4 lr0.10 n300":            dict(max_depth=4, learning_rate=0.10, n_estimators=300),
    "B depth6 lr0.10 n300":            dict(max_depth=6, learning_rate=0.10, n_estimators=300),
    "C depth8 lr0.10 n300":            dict(max_depth=8, learning_rate=0.10, n_estimators=300),
    "D depth6 lr0.05 n500":            dict(max_depth=6, learning_rate=0.05, n_estimators=500),
    "E depth6 lr0.10 n300 mcw5":       dict(max_depth=6, learning_rate=0.10, n_estimators=300, min_child_weight=5),
    "F depth4 lr0.05 n500 mcw5 l2=5":  dict(max_depth=4, learning_rate=0.05, n_estimators=500, min_child_weight=5, reg_lambda=5),
}
POWERS = [1.0, 0.5] # It results 12 candidates (6 tree configs x 2 weight powers) for CV tuning.
MIN_SERIOUS_RECALL = 0.50

Xt = pd.read_csv(f"{OUT_DIR}/X_train.csv")                    # files written by 09
yt = pd.read_csv(f"{OUT_DIR}/y_train.csv")["severity_class"]
X_test = pd.read_csv(f"{OUT_DIR}/X_test.csv")
y_test = pd.read_csv(f"{OUT_DIR}/y_test.csv")["severity_class"]
id_test = pd.read_csv(f"{OUT_DIR}/id_test.csv")["collision_index"]
y_int = le.transform(yt)

# CV: prepare each fold once per weight power, reuse for each tree config
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(Xt, yt))
t0 = time.time()
cv_rows = []
for power in POWERS:
    folds = []
    for tr, va in splits:
        Xr = Xt.iloc[tr]
        Xr = Xr.loc[:, (Xr != 0).any()]          # a category that does not occur in this training part cannot be learned
        w = class_weights(yt.iloc[tr], power)
        Xva = Xt.iloc[va][Xr.columns]
        folds.append((Xr.astype("float32"), y_int[tr], w, Xva.astype("float32"), y_int[va]))
    for name, params in TREES.items():
        aucs, f1s, rec, prec = [], [], [], []
        for Xr, yr, w, Xva, yva in folds:
            m = xgb.XGBClassifier(**BASE, **params).fit(Xr, yr, sample_weight=w)
            p = m.predict_proba(Xva); pred = p.argmax(1)
            aucs.append(roc_auc_score(yva, p, multi_class="ovr", average="macro"))
            pr, rc, f1, _ = precision_recall_fscore_support(yva, pred, labels=[0, 1, 2], zero_division=0)
            f1s.append(f1.mean()); rec.append(rc); prec.append(pr)
        rec = np.mean(rec, axis=0); prec = np.mean(prec, axis=0)
        cv_rows.append({"config": f"{name} | weight power {power}", "params": params, "weight_power": power,
                        "macro_auc_mean": float(np.mean(aucs)), "macro_auc_std": float(np.std(aucs)),
                        "macro_f1_mean": float(np.mean(f1s)),
                        "recall": dict(zip(CLASS_ORDER, rec.tolist())), "precision": dict(zip(CLASS_ORDER, prec.tolist())),
                        "macro_auc_folds": aucs})
        print(f"{name} | p={power}: AUC={np.mean(aucs):.4f}+-{np.std(aucs):.4f} F1={np.mean(f1s):.4f} "
              f"recall F/S/Sl={rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(cv_rows, open(f"{OUT_DIR}/cv_tuning_results.json", "w"), indent=2)
    del folds

ok = [r for r in cv_rows if r["recall"]["Serious"] >= MIN_SERIOUS_RECALL] # Filtering candidates that meet the Serious recall threshold for selection.
best = max(ok, key=lambda r: r["macro_auc_mean"]) if ok else max(cv_rows, key=lambda r: r["recall"]["Serious"])
print(f"\n{len(ok)} of {len(cv_rows)} candidates meet Serious recall >= {MIN_SERIOUS_RECALL}")
print("BEST:", best["config"], best["params"], flush=True)

# 2. final model on the full (non-resampled) training set
power = best["weight_power"]
w_tr = class_weights(yt, power)
Xtr = Xt.astype("float32"); Xte = X_test.astype("float32")
yte_raw = y_test.reset_index(drop=True); yte = le.transform(yte_raw)
final = xgb.XGBClassifier(**BASE, **best["params"]).fit(Xtr, y_int, sample_weight=w_tr)
final.save_model(f"{OUT_DIR}/xgb_model.json")

# Comparing with a class-weighted multinomial logistic regression baseline
sc = StandardScaler().fit(Xtr)
lr = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42).fit(sc.transform(Xtr), y_int, sample_weight=w_tr)

# test metrics and predictions   
def evaluate(proba):
    pred = proba.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(yte, pred, labels=[0, 1, 2], zero_division=0)
    ovr = [roc_auc_score((yte == i).astype(int), proba[:, i]) for i in range(3)]
    return {"accuracy": accuracy_score(yte, pred), # COMPUTES various evaluation metrics for the model predictions on the test set.
            "macro_auc_ovr": roc_auc_score(yte, proba, multi_class="ovr", average="macro"), # COMPUTES macro AUC using one-vs-rest approach.
            "auc_per_class": dict(zip(CLASS_ORDER, ovr)),
            "precision": dict(zip(CLASS_ORDER, pr.tolist())), "recall": dict(zip(CLASS_ORDER, rc.tolist())),
            "f1": dict(zip(CLASS_ORDER, f1.tolist())), "support": dict(zip(CLASS_ORDER, sup.tolist())),
            "macro_precision": float(pr.mean()), "macro_recall": float(rc.mean()), "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist()}

px, pl = final.predict_proba(Xte), lr.predict_proba(sc.transform(Xte)) # Computes predicted probabilities for the test set using both the final XGBoost model and the logistic regression baseline.
res = {"class_order": CLASS_ORDER, "imbalance_handling": "class weights (no resampling)",
       "best_config": best["config"], "best_params": best["params"], "best_weight_power": power,
       "selection_rule": f"max CV macro AUC subject to CV Serious recall >= {MIN_SERIOUS_RECALL}",
       "cv_tuning": cv_rows, "xgboost": evaluate(px), "logistic_regression_baseline": evaluate(pl)}
json.dump(res, open(f"{OUT_DIR}/model_evaluation_metrics.json", "w"), indent=2)
pd.DataFrame({"collision_index": id_test.values, "y_true": yte_raw.values,
              "y_pred_xgb": le.inverse_transform(px.argmax(1)),
              **{f"p_{c}": px[:, i] for i, c in enumerate(CLASS_ORDER)}}).to_csv(f"{OUT_DIR}/test_predictions.csv", index=False)
for k in ("xgboost", "logistic_regression_baseline"):
    r = res[k]; print(f"\n{k}: acc={r['accuracy']:.4f} macroAUC={r['macro_auc_ovr']:.4f} macroF1={r['macro_f1']:.4f}")
    print("  AUC/class", {c: round(v, 3) for c, v in r["auc_per_class"].items()})
    print("  P", {c: round(v, 3) for c, v in r["precision"].items()}, "R", {c: round(v, 3) for c, v in r["recall"].items()})
    print("  CM", r["confusion_matrix"])
print("DONE", flush=True)
