"""
Data Integration & Merging
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = "data"
UPLOAD_DIR = f"{DATA_DIR}/stats19_london"
OUT_DIR = "output"


# COLLISIONS: columns to DROP 
COLLISION_DROP = [
    "collision_ref_no",                    # not useful
    "first_road_number", "second_road_number",  # high-cardinality road IDs
    "local_authority_district",            # 100% missing (-1) in this extract
    "local_authority_highway",             # 99.997% identical to ons_district -> duplicate
    "local_authority_highway_current",     # 98.8% identical to ons_district -> duplicate
    "junction_detail_historic",            # historic duplicate of junction_detail
    "pedestrian_crossing_human_control_historic",      # historic name of pedestrian crossing
    "pedestrian_crossing_physical_facilities_historic",  # historic name of pedestrian crossing
    "carriageway_hazards_historic",        # historic duplicate of carriageway_hazards
    "enhanced_severity_collision",         # 82% missing (-1), not usable
    "collision_injury_based",              # target-adjacent flag, redundant with collision_severity
    "collision_adjusted_severity_serious", # adjustment unnecessary: Met Police fully IBRS since 2015
    "collision_adjusted_severity_slight",  # (see DfT severity-adjustment guidance)
    "did_police_officer_attend_scene_of_accident",  # post-event admin field, not in our 3 domains
]

collisions = pd.read_csv(f"{UPLOAD_DIR}/london_collisions_last5y.csv")
collisions = collisions.drop(columns=[c for c in COLLISION_DROP if c in collisions.columns])
print(f"Collisions: {collisions.shape[0]:,} rows, {collisions.shape[1]} columns kept "
      f"(dropped {len(COLLISION_DROP)})")

# VEHICLES
VEHICLE_COLS = [
    "collision_index", "vehicle_reference", "vehicle_type",
    "skidding_and_overturning", "escooter_flag",
    "sex_of_driver", "age_of_driver",
    "vehicle_manoeuvre", "hit_object_in_carriageway",
    "hit_object_off_carriageway", "vehicle_leaving_carriageway",
]
vehicles = pd.read_csv(f"{UPLOAD_DIR}/london_vehicles_last5y.csv", usecols=VEHICLE_COLS)
print(f"Vehicles: {vehicles.shape[0]:,} rows, {vehicles.shape[1]} columns loaded")

# CASUALTIES
CASUALTY_COLS = [
    "collision_index", "casualty_reference", "casualty_type",
    "age_of_casualty", "sex_of_casualty", "casualty_severity",
    "pedestrian_location",
]
casualties = pd.read_csv(f"{UPLOAD_DIR}/london_casualties_last5y.csv", usecols=CASUALTY_COLS)
print(f"Casualties: {casualties.shape[0]:,} rows, {casualties.shape[1]} columns loaded")

##checking for collision_index column whether it is unique or not

n_collisions_unique = collisions["collision_index"].nunique()
assert n_collisions_unique == len(collisions), \
    "collisions.csv has duplicate collision_index values"

##Converting -1 values into Nan values to not include when calculating the averages,minimums etc


casualties["age_valid"] = casualties["age_of_casualty"].where(casualties["age_of_casualty"] >= 0)
vehicles["driver_age_valid"] = vehicles["age_of_driver"].where(vehicles["age_of_driver"] >= 0)


def _mode_or_missing(s, exclude=(-1, 99)):
    """Most frequent value in a group, excluding missing/unknown codes where possible."""
    valid = s[~s.isin(exclude)]
    if len(valid) > 0:
        return valid.mode().iloc[0]
    if len(s) > 0:
        return s.mode().iloc[0]
    return -1


# 3. Aggregating casualties to collision level

casualty_agg = casualties.groupby("collision_index").agg(
    n_casualties_actual=("casualty_reference", "count"),
    n_pedestrian_casualties=("casualty_type", lambda s: (s == 0).sum()),
    n_cyclist_casualties=("casualty_type", lambda s: (s == 1).sum()),
    n_child_casualties=("age_valid", lambda s: (s < 16).sum()),
    n_elderly_casualties=("age_valid", lambda s: (s >= 70).sum()),
    n_male_casualties=("sex_of_casualty", lambda s: (s == 1).sum()),
    n_female_casualties=("sex_of_casualty", lambda s: (s == 2).sum()),
    worst_casualty_severity=("casualty_severity", "min"),   # 1=Fatal is worst
    mean_casualty_age=("age_valid", "mean"),
    any_pedestrian_crossing_road=("pedestrian_location", lambda s: s.isin([1, 2, 3, 4, 5]).sum() > 0),
).reset_index()


# 4. Aggregate vehicles to collision level

vehicle_agg = vehicles.groupby("collision_index").agg(
    n_vehicles_actual=("vehicle_reference", "count"),
    n_pedal_cycles=("vehicle_type", lambda s: (s == 1).sum()),
    n_motorcycles=("vehicle_type", lambda s: s.isin([2, 3, 4, 5, 23, 97]).sum()),
    n_cars=("vehicle_type", lambda s: (s == 9).sum()),
    n_goods_vehicles=("vehicle_type", lambda s: s.isin([19, 20, 21, 98]).sum()),
    n_buses=("vehicle_type", lambda s: s.isin([10, 11]).sum()),
    any_skidding_overturning=("skidding_and_overturning", lambda s: (s > 0).sum() > 0),
    n_escooters=("escooter_flag", lambda s: (s == 1).sum()),
    min_driver_age=("driver_age_valid", "min"),
    max_driver_age=("driver_age_valid", "max"),
    n_male_drivers=("sex_of_driver", lambda s: (s == 1).sum()),
    n_female_drivers=("sex_of_driver", lambda s: (s == 2).sum()),
    main_vehicle_manoeuvre=("vehicle_manoeuvre", _mode_or_missing),
    any_hit_object_in_carriageway=("hit_object_in_carriageway", lambda s: (~s.isin([0, -1, 99])).sum() > 0),
    any_hit_object_off_carriageway=("hit_object_off_carriageway", lambda s: (~s.isin([0, -1, 99])).sum() > 0),
    any_vehicle_left_carriageway=("vehicle_leaving_carriageway", lambda s: (~s.isin([0, -1, 9])).sum() > 0),
).reset_index()

del casualties, vehicles  

# 5. Merge everything on collision_index

merged = collisions.merge(casualty_agg, on="collision_index", how="left")
merged = merged.merge(vehicle_agg, on="collision_index", how="left")
del collisions, casualty_agg, vehicle_agg

# check for the number of rows - for catching any row duplication

print(f"\nMerged row count: {len(merged):,}")
assert len(merged) == n_collisions_unique, "Row count changed during merge"


# convert any code like -1,99 into proper NaN 

NEG1_TO_NAN = [
    "junction_detail", "junction_control", "second_road_class",
    "pedestrian_crossing", "carriageway_hazards", "special_conditions_at_site",
    "trunk_road_flag", "main_vehicle_manoeuvre",
]
for c in NEG1_TO_NAN:
    if c in merged.columns:
        merged[c] = merged[c].replace(-1, np.nan)

# main_vehicle_manoeuvre: 99 also means "unknown" per STATS19 guidance
merged["main_vehicle_manoeuvre"] = merged["main_vehicle_manoeuvre"].replace(99, np.nan)

# 6b. Domain-knowledge labelling of junction_control
# junction_control is empty for almost all collisions that did not happen at a
# junction. This is not missing data: junction control does not apply there, so
# these rows are labelled "Not applicable (not at junction)". All other missing
# values are kept and become an "Unknown" category later (09_encoding.py).
merged["junction_control"] = merged["junction_control"].fillna(-2)
merged["junction_control"] = merged["junction_control"].replace(
    -2, "Not applicable (not at junction)"
)
# for the small remainder of junction_control NaNs where junction_detail
# was NOT 0 (i.e. genuinely a junction but control type unrecorded),
# the line above would have mislabelled them - fix those back to NaN
mask_wrong = (merged["junction_control"] == "Not applicable (not at junction)") & \
             (merged["junction_detail"] != 0)
merged.loc[mask_wrong, "junction_control"] = np.nan
print(f"\njunction_control: {(merged['junction_control'] == 'Not applicable (not at junction)').sum():,} "
      f"rows relabelled as 'Not applicable (not at junction)'; "
      f"{merged['junction_control'].isna().sum():,} rows remain unknown")


# Last quality Checks for the aggregated,raw number of vehicles,,number of causalties matching

mismatch_vehicles = (merged["number_of_vehicles"] != merged["n_vehicles_actual"]).sum()
mismatch_casualties = (merged["number_of_casualties"] != merged["n_casualties_actual"]).sum()
severity_mismatch = (merged["collision_severity"] != merged["worst_casualty_severity"]).sum()

print(f"\n--- Data quality checks ---")
print(f"number_of_vehicles mismatch: {mismatch_vehicles:,} ({mismatch_vehicles/len(merged):.2%})")
print(f"number_of_casualties mismatch: {mismatch_casualties:,} ({mismatch_casualties/len(merged):.2%})")
print(f"collision_severity vs worst_casualty_severity mismatch: {severity_mismatch:,} "
      f"({severity_mismatch/len(merged):.2%})")


# 8. Saving 

os.makedirs(OUT_DIR, exist_ok=True)
out_path = f"{OUT_DIR}/london_collisions_merged.csv"
merged.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
print(f"Final shape: {merged.shape}  (v1 was 111,456 x 70)")
print(f"File size: {os.path.getsize(out_path)/1e6:.1f} MB")
