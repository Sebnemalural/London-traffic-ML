"""
Bootstrap 95% confidence intervals for the main model's test-set results.
Run from inside this folder:  python bootstrap_ci.py
Reads ../output/test_predictions.csv (written by 11). Nothing else is changed.
The 22,292 test collisions are resampled with replacement 1,000 times (simple
bootstrap, not stratified, seed 42) and each metric is recalculated every time.
The interval is the 2.5th to 97.5th percentile of the 1,000 values. The trained
model is fixed, so the interval shows test-set sampling uncertainty only.
Every resample is checked to contain all three classes.
"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

CLASSES = ["Fatal", "Serious", "Slight"]
d = pd.read_csv("../output/test_predictions.csv")
y = d["y_true"].map({c: i for i, c in enumerate(CLASSES)}).values
pred = d["y_pred_xgb"].map({c: i for i, c in enumerate(CLASSES)}).values
prob = d[["p_Fatal", "p_Serious", "p_Slight"]].values


def metrics(idx):
    yt, yp, pp = y[idx], pred[idx], prob[idx]
    fatal_pred = (yp == 0).sum()
    return {"Macro AUC": roc_auc_score(yt, pp, multi_class="ovr", average="macro"),
            "Macro F1": f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0),
            "Serious recall": ((yp == 1) & (yt == 1)).sum() / (yt == 1).sum(),
            "Fatal recall": ((yp == 0) & (yt == 0)).sum() / (yt == 0).sum(),
            "Fatal precision": ((yp == 0) & (yt == 0)).sum() / fatal_pred if fatal_pred else np.nan}


point = metrics(np.arange(len(y)))
rng = np.random.default_rng(42)
rows, min_fatal, no_fatal_pred = [], len(y), 0
for _ in range(1000):
    idx = rng.integers(0, len(y), len(y))
    n_per_class = np.bincount(y[idx], minlength=3)
    assert (n_per_class > 0).all(), "a resample is missing a class"
    min_fatal = min(min_fatal, n_per_class[0])
    no_fatal_pred += int((pred[idx] == 0).sum() == 0)
    rows.append(metrics(idx))
boot = pd.DataFrame(rows)
print(f"Resamples: 1000, fewest Fatal collisions in a resample: {min_fatal}, resamples with no Fatal prediction: {no_fatal_pred}")
res = {}
for k in point:
    lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
    res[k] = {"estimate": round(float(point[k]), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}
    print(f"{k:16s} {point[k]:.3f}   95% CI {lo:.3f} to {hi:.3f}")
res["_check"] = {"resamples": 1000, "fewest_fatal_in_a_resample": int(min_fatal), "resamples_without_fatal_prediction": no_fatal_pred}
json.dump(res, open("bootstrap_ci.json", "w"), indent=2)
