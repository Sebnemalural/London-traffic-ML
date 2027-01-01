"""
Derives the 3-class severity target (Fatal / Serious / Slight), derives the
temporal features, applies the drop decisions (validation-only fields, redundant
derived features, leakage risks, near-constant fields, raw geographic
identifiers) and saves london_collisions_model_ready.csv.
"""

import pandas as pd
import numpy as np

OUT_DIR = "output"

df = pd.read_csv(f"{OUT_DIR}/london_collisions_merged.csv", low_memory=False)


# 1. Target variable derivation (3-class: Fatal / Serious / Slight)

# STATS19 encodes missing/invalid values as -1 (a real integer, not NaN)
# Replace -1 with real NaN first,
# so dropna and the .map() both behave as expected.
df["collision_severity"] = df["collision_severity"].replace(-1, np.nan)

df = df.dropna(subset=["collision_severity"]).copy()

# Kept as a 3-class target: Fatal and Serious are modelled as separate classes
# rather than merged into a binary KSI label, so the model can show what
# is different about fatal collisions.

SEVERITY_LABELS = {1: "Fatal", 2: "Serious", 3: "Slight"}
df["severity_class"] = df["collision_severity"].map(SEVERITY_LABELS)

print(f"\nTarget distribution:\n{df['severity_class'].value_counts()}")
print(f"Class proportions:\n{df['severity_class'].value_counts(normalize=True)}")


# 2. junction_control label

df["junction_control"] = df["junction_control"].replace("Not applicable (not at junction)", "Not applicable")


# 3. Drop decisions

DROP_VALIDATION_ONLY = ["n_casualties_actual", "n_vehicles_actual"] # This was used to validate the derived casualty/vehicle counts, but is not a predictor itself.
DROP_LEAKAGE = ["worst_casualty_severity", "collision_severity"]  # collision_severity retained separately as the source of severity_class, not as a predictor.
DROP_REDUNDANT = ["mean_casualty_age", "max_driver_age"]  # we keep min_driver_age instead
DROP_DEMOGRAPHIC = ["n_male_casualties", "n_female_casualties", "n_male_drivers", "n_female_drivers"]
DROP_CASUALTY_DERIVED = [
    "number_of_casualties", "n_pedestrian_casualties", "n_cyclist_casualties",
    "n_child_casualties", "n_elderly_casualties", "any_pedestrian_crossing_road",
]
DROP_NEAR_CONSTANT = ["police_force"]  
DROP_RAW_GEOGRAPHIC_IDENTIFIERS = [
    "location_easting_osgr", "location_northing_osgr",
    "longitude", "latitude", "local_authority_ons_district",
    "lsoa_of_accident_location",
]  

   # location features are not included in the model.
   # Because the model learns road,behavioural,temporal patterns that are predictive of severity.
   # collision_index is not dropped here: it is not a predictor, but later scripts use it as
   # an ID to link each test collision to its ward (collision_ward_lookup.csv).
  
DROP_OTHER = ["collision_year", "date", "time"] # will be dropped later.

ALL_DROPS = (DROP_VALIDATION_ONLY + DROP_LEAKAGE + DROP_REDUNDANT + DROP_DEMOGRAPHIC +
             DROP_CASUALTY_DERIVED + DROP_NEAR_CONSTANT + DROP_RAW_GEOGRAPHIC_IDENTIFIERS + DROP_OTHER)


# 4. Temporal feature derivation (before dropping date/time)

df["hour"] = pd.to_datetime(df["time"], format="%H:%M", errors="coerce").dt.hour
df["is_weekend"] = df["day_of_week"].isin([1, 7]).astype(int)  # STATS19: 1=Sunday, 7=Saturday.
_dates = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
df["month"] = _dates.dt.month
df["is_night"] = ((df["hour"] >= 20) | (df["hour"] <= 5)).astype(int)


# 5. Apply drops

df_model = df.drop(columns=[c for c in ALL_DROPS if c in df.columns])

# 6. Domain classification of the final predictors (used for the report, Figure 7; not used by the models)

ROAD_INFRASTRUCTURE = [
    "first_road_class", "road_type", "speed_limit", "junction_detail",
    "junction_control", "second_road_class", "pedestrian_crossing",
    "urban_or_rural_area", "trunk_road_flag",
]
ENVIRONMENTAL = [
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "special_conditions_at_site", "carriageway_hazards",
]
TEMPORAL = ["day_of_week", "hour", "is_weekend", "month", "is_night"]
BEHAVIOURAL_AND_COLLISION_CIRCUMSTANCES = [   # vehicle manoeuvre and collision circumstances
    "main_vehicle_manoeuvre", "any_skidding_overturning",
    "any_hit_object_in_carriageway", "any_hit_object_off_carriageway",
    "any_vehicle_left_carriageway",
]
VEHICLE_COMPOSITION = [
    "number_of_vehicles", "n_pedal_cycles", "n_motorcycles", "n_cars", "n_goods_vehicles", "n_buses",
    "n_escooters", "min_driver_age",
]


df_model.to_csv(f"{OUT_DIR}/london_collisions_model_ready.csv", index=False)
print(f"Saved: {OUT_DIR}/london_collisions_model_ready.csv, shape={df_model.shape}")
