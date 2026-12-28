"""
XGBoost tuning (leakage-free 5-fold CV), final model, baseline, test metrics
============================================================================
1. Hyperparameter candidates are compared with stratified 5-fold CV on the
   ORIGINAL (non-resampled) training rows; SMOTE-NC, rounding and one-hot
   encoding are fitted inside each fold's training part only.
2. The best candidate (macro one-vs-rest AUC) is refit on the full resampled
   training set (output/X_train_resampled.csv) and scored once on the test set.
3. A multinomial logistic regression baseline is scored the same way.
"""
import json, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, f1_score, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
import xgboost as xgb
from common_prep import *

le = LabelEncoder().fit(CLASS_ORDER)
BASE = dict(objective="multi:softprob", num_class=3, subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=42, n_jobs=-1)
CANDIDATES = {
    "A depth4 lr0.10 n300":            dict(max_depth=4, learning_rate=0.10, n_estimators=300),
    "B depth6 lr0.10 n300":            dict(max_depth=6, learning_rate=0.10, n_estimators=300),
    "C depth8 lr0.10 n300":            dict(max_depth=8, learning_rate=0.10, n_estimators=300),
    "D depth6 lr0.05 n500":            dict(max_depth=6, learning_rate=0.05, n_estimators=500),
    "E depth6 lr0.10 n300 mcw5":       dict(max_depth=6, learning_rate=0.10, n_estimators=300, min_child_weight=5),
    "F depth4 lr0.05 n500 mcw5 l2=5":  dict(max_depth=4, learning_rate=0.05, n_estimators=500, min_child_weight=5, reg_lambda=5),
}

X_train, X_test, y_train, y_test, id_train, id_test, meta = load_and_split()
y_tr_int = le.transform(y_train)

# ---- 1. leakage-free CV: build the encoded folds once, reuse for each candidate
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = []
t0 = time.time()
Xt = X_train.reset_index(drop=True); yt = y_train.reset_index(drop=True)
for k, (tr, va) in enumerate(skf.split(Xt, yt), 1):
    Xr, yr = resample_encode(Xt.iloc[tr], yt.iloc[tr], meta)
    Xva = encode_like(Xt.iloc[va], Xr.columns)
    folds.append((Xr.astype("float32"), le.transform(yr), Xva.astype("float32"), le.transform(yt.iloc[va])))
    print(f"fold {k} prepared ({time.time()-t0:.0f}s)", flush=True)

cv_rows = []
for name, params in CANDIDATES.items():
    aucs, f1s = [], []
    for Xr, yr, Xva, yva in folds:
        m = xgb.XGBClassifier(**BASE, **params).fit(Xr, yr)
        p = m.predict_proba(Xva)
        aucs.append(roc_auc_score(yva, p, multi_class="ovr", average="macro"))
        f1s.append(f1_score(yva, p.argmax(1), average="macro"))
    cv_rows.append({"config": name, "params": params, "macro_auc_mean": float(np.mean(aucs)),
                    "macro_auc_std": float(np.std(aucs)), "macro_f1_mean": float(np.mean(f1s)),
                    "macro_f1_std": float(np.std(f1s)), "macro_auc_folds": aucs})
    print(f"{name}: AUC={np.mean(aucs):.4f}+-{np.std(aucs):.4f}  F1={np.mean(f1s):.4f}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(cv_rows, open(f"{OUT_DIR}/cv_tuning_results.json", "w"), indent=2)

best = max(cv_rows, key=lambda r: r["macro_auc_mean"])
print("\nBEST:", best["config"], best["params"], flush=True)
del folds

# ---- 2. final model on full resampled training set
Xtr = pd.read_csv(f"{OUT_DIR}/X_train_resampled.csv")
ytr = le.transform(pd.read_csv(f"{OUT_DIR}/y_train_resampled.csv")["severity_class"])
Xte = pd.read_csv(f"{OUT_DIR}/X_test.csv")
yte_raw = pd.read_csv(f"{OUT_DIR}/y_test.csv")["severity_class"]
yte = le.transform(yte_raw)

final = xgb.XGBClassifier(**BASE, **best["params"]).fit(Xtr, ytr)
final.save_model(f"{OUT_DIR}/xgb_model.json")

sc = StandardScaler().fit(Xtr)
lr = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42).fit(sc.transform(Xtr), ytr)

def evaluate(proba):
    pred = proba.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(yte, pred, labels=[0, 1, 2], zero_division=0)
    ovr = [roc_auc_score((yte == i).astype(int), proba[:, i]) for i in range(3)]
    return {"accuracy": accuracy_score(yte, pred),
            "macro_auc_ovr": roc_auc_score(yte, proba, multi_class="ovr", average="macro"),
            "auc_per_class": dict(zip(CLASS_ORDER, ovr)),
            "precision": dict(zip(CLASS_ORDER, pr.tolist())), "recall": dict(zip(CLASS_ORDER, rc.tolist())),
            "f1": dict(zip(CLASS_ORDER, f1.tolist())), "support": dict(zip(CLASS_ORDER, sup.tolist())),
            "macro_precision": float(pr.mean()), "macro_recall": float(rc.mean()), "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist()}

px, pl = final.predict_proba(Xte), lr.predict_proba(sc.transform(Xte))
res = {"class_order": CLASS_ORDER, "best_config": best["config"], "best_params": best["params"],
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
