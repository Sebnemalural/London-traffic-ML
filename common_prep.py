"""Shared preprocessing for the modelling scripts (09, 11, 13, 14).
Keeps the train/test split, one-hot encoding and class weights identical
wherever they are used (full training set and CV folds). The main model handles
the class imbalance with class weights; resample_encode (SMOTE-NC) is kept only
for the sensitivity analysis in 13."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC

OUT_DIR = "output"
ID_COL = "collision_index"
CATEGORICAL_COLS = [
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "second_road_class", "pedestrian_crossing", "special_conditions_at_site",
    "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "main_vehicle_manoeuvre", "day_of_week", "month",
]
CLASS_ORDER = ["Fatal", "Serious", "Slight"]


def load_and_split(drop=()):
    df = pd.read_csv(f"{OUT_DIR}/london_collisions_model_ready.csv", low_memory=False)
    df = df.drop(columns=list(drop))
    for c in drop:
        if c in CATEGORICAL_COLS: CATEGORICAL_COLS.remove(c)
    ids = df[ID_COL]
    y = df["severity_class"]
    X = df.drop(columns=["severity_class", ID_COL])
    boolean_cols = [c for c in X.columns if X[c].dtype == bool]
    numeric_cols = [c for c in X.columns if c not in CATEGORICAL_COLS + boolean_cols]
    for c in boolean_cols:
        X[c] = X[c].astype(int)
    for c in CATEGORICAL_COLS:
        X[c] = X[c].where(X[c].notna(), "Unknown").astype(str)
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids, test_size=0.2, stratify=y, random_state=42)
    # numeric columns that hold whole numbers in the real data (counts, hour, age...)
    int_like = [c for c in numeric_cols if (X_train[c].dropna() % 1 == 0).all()]
    med = X_train[numeric_cols].median()
    X_train = X_train.copy(); X_test = X_test.copy()
    X_train[numeric_cols] = X_train[numeric_cols].fillna(med)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(med)
    meta = dict(boolean_cols=boolean_cols, numeric_cols=numeric_cols, int_like=int_like)
    return X_train, X_test, y_train, y_test, id_train, id_test, meta


def resample_encode(X_tr, y_tr, meta, seed=42):
    """SMOTE-NC on raw columns -> round whole-number features -> one-hot."""
    mask = [c in CATEGORICAL_COLS + meta["boolean_cols"] for c in X_tr.columns]
    Xr, yr = SMOTENC(categorical_features=mask, random_state=seed).fit_resample(X_tr, y_tr)
    for c in meta["int_like"]:
        Xr[c] = Xr[c].astype(float).round().clip(X_tr[c].min(), X_tr[c].max())
    for c in CATEGORICAL_COLS:
        Xr[c] = Xr[c].astype(str)
    Xr_enc = pd.get_dummies(Xr, columns=CATEGORICAL_COLS, dummy_na=False)
    return Xr_enc, pd.Series(yr, name="severity_class")


def encode_like(X, columns):
    X = X.copy()
    for c in CATEGORICAL_COLS:
        X[c] = X[c].astype(str)
    return pd.get_dummies(X, columns=CATEGORICAL_COLS, dummy_na=False).reindex(columns=columns, fill_value=0)


def weighted_encode(X_tr, y_tr, power=1.0):
    """Class-weight version of the training data: NO resampling, only one-hot encoding.
    Weight of class c = (n / (3 * n_c)) ** power; power=1 is the usual 'balanced' weighting,
    power=0.5 is the square-root (softer) version. Returns encoded X and per-row weights."""
    X = X_tr.copy()
    for c in CATEGORICAL_COLS:
        X[c] = X[c].astype(str)
    Xe = pd.get_dummies(X, columns=CATEGORICAL_COLS, dummy_na=False)
    counts = y_tr.value_counts()
    w = y_tr.map((len(y_tr) / (3 * counts)) ** power).values.astype("float64")
    return Xe, w
