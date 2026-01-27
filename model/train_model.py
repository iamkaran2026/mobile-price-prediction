import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.feature_utils import extract_camera_mp, map_processor_score

# -----------------------------
# Config
# -----------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5

BASE_DIR = PROJECT_ROOT
DEFAULT_DATA_PATH = BASE_DIR / "dataset" / "mobile_price_india_realistic.csv"
DATA_PATH = Path(os.getenv("MOBILE_PRICE_DATA", DEFAULT_DATA_PATH))

MODEL_DIR = Path("model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PIPE_PATH = MODEL_DIR / "price_pipeline.pkl"
INFO_PATH = MODEL_DIR / "training_info.json"

# -----------------------------
# Load data
# -----------------------------
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}. Set MOBILE_PRICE_DATA to the CSV path."
    )

df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())

# Remove duplicates
before = df.shape[0]
df = df.drop_duplicates()
print(f"\nRemoved duplicates: {before - df.shape[0]} (new shape: {df.shape})")

# Ensure required columns exist
required_cols = [
    "company","model","launch_price_inr","old","battery","ram","storage",
    "processor","camera","charging_watt","price"
]
missing_cols = set(required_cols) - set(df.columns)
if missing_cols:
    raise ValueError(f"Missing required columns in dataset: {missing_cols}")

# -----------------------------
# Feature Engineering
# -----------------------------
df["camera_mp"] = df["camera"].apply(extract_camera_mp)
df["processor_score"] = df["processor"].apply(map_processor_score)

# Keep only rows with available target
df = df.dropna(subset=["price"]).copy()
y = df["price"].astype(float)

# We’ll use only features available (or easily derived) at inference time
numeric_features = [
    "old","battery","ram","storage",
    "charging_watt","launch_price_inr",
    "processor_score","camera_mp"
]
categorical_features = ["company","model","processor"]

X = df[numeric_features + categorical_features].copy()

# -----------------------------
# Preprocess / Pipelines
# -----------------------------
num_pipe = Pipeline(steps=[
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

cat_pipe = Pipeline(steps=[
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ],
    remainder="drop"
)

candidates = {
    "LinearRegression": LinearRegression(),
    "Ridge(alpha=10)": Ridge(alpha=10, random_state=RANDOM_STATE),
    "RandomForest": RandomForestRegressor(
        n_estimators=350, min_samples_split=4, min_samples_leaf=2,
        n_jobs=-1, random_state=RANDOM_STATE
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        learning_rate=0.08, max_iter=600, random_state=RANDOM_STATE
    )
}

pipelines = {
    name: Pipeline(steps=[("prep", preprocess), ("model", mdl)])
    for name, mdl in candidates.items()
}

# -----------------------------
# Train / Select best by CV
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
cv_results = {}

for name, pipe in pipelines.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
    cv_results[name] = {"r2_mean": float(np.mean(scores)), "r2_std": float(np.std(scores))}
    print(f"[CV] {name}: R²={cv_results[name]['r2_mean']:.4f} ± {cv_results[name]['r2_std']:.4f}")

best_name = max(cv_results, key=lambda k: cv_results[k]["r2_mean"])
best_pipe = pipelines[best_name]
print(f"\nSelected best model: {best_name}")

best_pipe.fit(X_train, y_train)

# Evaluate
def eval_split(y_true, y_pred, name):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    print(f"\n{name} metrics -> R²: {r2:.4f} | MAE: {mae:,.0f} | RMSE: {rmse:,.0f}")
    return {"r2": float(r2), "mae": float(mae), "rmse": float(rmse)}

train_metrics = eval_split(y_train, best_pipe.predict(X_train), "Train")
test_metrics  = eval_split(y_test,  best_pipe.predict(X_test),  "Test")

# -----------------------------
# Save pipeline + training info
# -----------------------------
joblib.dump(best_pipe, PIPE_PATH)

info = {
    "data_path": str(Path(DATA_PATH).resolve()),
    "rows": int(df.shape[0]),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "model": best_name,
    "cv": cv_results,
    "train": train_metrics,
    "test": test_metrics,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "folds": N_FOLDS
}
with open(INFO_PATH, "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2)

print(f"\nSaved pipeline to: {PIPE_PATH}")
print(f"Saved training info to: {INFO_PATH}")
