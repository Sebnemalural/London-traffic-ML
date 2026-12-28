"""
Train/test split and encoding
Reads london_collisions_model_ready.csv and prepares the data for the models:
1. Missing categorical values become their own category, "Unknown".
2. Stratified 80/20 train/test split.
3. Missing numeric values (only driver age) are filled with the TRAIN median
   (the same value is used for the test set).
4. Categorical variables are one-hot encoded; the test set gets the train columns.
Class imbalance is not handled here: class weights are added in 11, 13 and 14.
Saves X, y and id files for train and test (read by 11, 12, 13 and 14).   
"""
import pandas as pd
from sklearn.model_selection import train_test_split

OUT_DIR = "output"
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]

df = pd.read_csv(f"{OUT_DIR}/london_collisions_model_ready.csv", low_memory=False)
ids = df["collision_index"]
y = df["severity_class"]
X = df.drop(columns=["severity_class", "collision_index"])

# True/False columns -> 1/0
bool_cols = [c for c in X.columns if X[c].dtype == bool]
X[bool_cols] = X[bool_cols].astype(int)
numeric_cols = [c for c in X.columns if c not in CATEGORICAL_COLS + bool_cols]

# 1. Missing categorical values -> "Unknown"
for c in CATEGORICAL_COLS:
    X[c] = X[c].fillna("Unknown").astype(str)

# 2. Stratified 80/20 split
X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X, y, ids, test_size=0.2, stratify=y, random_state=42)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train class counts: {y_train.value_counts().to_dict()}")
print(f"Train class distribution: {y_train.value_counts(normalize=True).round(4).to_dict()}")

# 3. Missing numeric values -> median of the train set
medians = X_train[numeric_cols].median()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[numeric_cols] = X_train[numeric_cols].fillna(medians)
X_test[numeric_cols] = X_test[numeric_cols].fillna(medians)

# 4. One-hot encoding (test set gets the same columns as the train set)
X_train_enc = pd.get_dummies(X_train, columns=CATEGORICAL_COLS)
X_test_enc = pd.get_dummies(X_test, columns=CATEGORICAL_COLS).reindex(columns=X_train_enc.columns, fill_value=0)
print(f"After one-hot encoding: {X_train_enc.shape[1]} features")

# Check: does any one-hot column exist in only one of the two sets?
test_dummies = pd.get_dummies(X_test, columns=CATEGORICAL_COLS)   # before matching to the train columns
test_only = [c for c in test_dummies.columns if c not in X_train_enc.columns]
train_only = [c for c in X_train_enc.columns
              if X_train_enc[c].sum() > 0 and X_test_enc[c].sum() == 0]
print("Columns only in the test set (dropped by the matching):", test_only if test_only else "none")
print("Columns only in the train set (all zeros in the test set):",
      ", ".join(f"{c} ({int(X_train_enc[c].sum())} train row)" for c in train_only) if train_only else "none")

X_train_enc.to_csv(f"{OUT_DIR}/X_train.csv", index=False)
y_train.to_csv(f"{OUT_DIR}/y_train.csv", index=False)
id_train.to_csv(f"{OUT_DIR}/id_train.csv", index=False)
X_test_enc.to_csv(f"{OUT_DIR}/X_test.csv", index=False)
y_test.to_csv(f"{OUT_DIR}/y_test.csv", index=False)
id_test.to_csv(f"{OUT_DIR}/id_test.csv", index=False)
X_train.to_csv(f"{OUT_DIR}/X_train_raw.csv", index=False)   # before one-hot, only used for SMOTE-NC in 13
print(f"Saved train/test files to {OUT_DIR}")
