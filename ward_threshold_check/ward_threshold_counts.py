"""
Check: which wards does the limit on test collisions keep?
No SHAP and no model are needed here, only collision counts per ward.
For limits of 10, 20, 30 and 50 test collisions per ward this script shows:
  - how many wards are kept and how many are left out,
  - the number of test collisions per kept ward (min, 25%, median, 75%, max),
  - how many of the densest wards are kept. Two groups are used, both already used
    in the report: the 11 wards with the highest mean KSI density, and the 25% of
    wards with the highest mean KSI density (same 25% rule as in 12_shap_analysis.py),
  - the median KSI density of the wards that are left out and of those that are kept.
"""
import pandas as pd

OUT_DIR = "../output"
LIMITS = [10, 20, 30, 50]
N_TOP = 11            # the 11 top-ranked wards named in the report (Section 7.5)

ids = pd.read_csv(f"{OUT_DIR}/id_test.csv")[["collision_index"]]
lookup = pd.read_csv(f"{OUT_DIR}/collision_ward_lookup.csv")
dens = pd.read_csv(f"{OUT_DIR}/ward_ksi_density_stats.csv")[["ward_code", "ward_name", "ksi_density_mean"]]

n_test = ids.merge(lookup[["collision_index", "ward_code"]], on="collision_index", how="left") \
            .groupby("ward_code").size().rename("n_test")
w = dens.merge(n_test, on="ward_code", how="left").fillna({"n_test": 0})
w["n_test"] = w["n_test"].astype(int)
w = w.sort_values("ksi_density_mean", ascending=False).reset_index(drop=True)
w["top11"] = w.index < N_TOP
w["top25pct"] = w["ksi_density_mean"] >= w["ksi_density_mean"].quantile(0.75)
print(f"{len(w)} wards; {int(w.n_test.sum())} test collisions linked to a ward; "
      f"top 25% = {int(w.top25pct.sum())} wards")

print(f"\nThe {N_TOP} wards with the highest mean KSI density")
print(w.loc[w.top11, ["ward_name", "n_test"]].to_string(index=False))

rows = []
for lim in LIMITS:
    k = w[w.n_test >= lim]; d = w[w.n_test < lim]
    q = k.n_test.quantile([0.25, 0.5, 0.75])
    rows.append({"limit": lim, "wards_kept": len(k), "wards_left_out": len(d),
                 "test_collisions_per_kept_ward_min": int(k.n_test.min()),
                 "p25": q[0.25], "median": q[0.5], "p75": q[0.75],
                 "max": int(k.n_test.max()),
                 "top11_kept": int(k.top11.sum()),
                 "top25pct_kept": int(k.top25pct.sum()),
                 "top25pct_total": int(w.top25pct.sum()),
                 "median_density_kept": k.ksi_density_mean.median(),
                 "median_density_left_out": d.ksi_density_mean.median()})
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\nKept wards for each limit")
print(res.drop(columns=["median_density_kept", "median_density_left_out"]).round(1).to_string(index=False))
print("\nMedian KSI density (kept / left out), ratio kept to left out")
for r in rows:
    print(f"  limit {r['limit']:2d}: {r['median_density_kept']:.3e} / {r['median_density_left_out']:.3e}"
          f"  ratio {r['median_density_kept'] / r['median_density_left_out']:.2f}")
for lim in LIMITS:
    print(f"\nTop-{N_TOP} wards kept at limit {lim}:",
          ", ".join(w[(w.n_test >= lim) & w.top11].ward_name) or "none")
res.to_csv("ward_threshold_counts.csv", index=False)
print("\nSaved: ward_threshold_counts.csv")
