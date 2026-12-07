"""
ML part of City Guard: predicts whether it will rain TOMORROW in a Pakistani city.

Models compared: Logistic Regression and Random Forest.
Label   : rain_tomorrow (already provided in pakistan_weather_dataset.csv).
Features: today's temperature, humidity, dew point, pressure, wind, cloud cover,
          visibility, UV, AQI, pressure change, and past rainfall.
          (rainfall_mm / rain_today are NOT used -> no same-day label leakage)
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_FILE = "rain_model.joblib"

CANDIDATE_FEATURES = [
    "min_temp_c",
    "max_temp_c",
    "avg_temp_c",
    "humidity_pct",
    "dew_point_c",
    "pressure_hpa",
    "wind_speed_kmh",
    "cloud_cover_pct",
    "visibility_km",
    "uv_index",
    "aqi",
    "pressure_change_24h",
    "prev_day_rainfall_mm",
    "rain_last_3_days_mm",
    "elevation_m",
    "month",
]


def build_daily_table(df):
    """Prepare daily records with features + tomorrow's rain label."""
    feats = [c for c in CANDIDATE_FEATURES if c in df.columns]
    daily = df.sort_values(["city_key", "date"]).copy()

    if "month" not in daily.columns:
        daily["month"] = pd.to_datetime(daily["date"]).dt.month

    if "rain_tomorrow" not in daily.columns:
        rainy = (daily["rainfall_mm"] >= 1.0).astype(int)
        daily["rain_tomorrow"] = rainy.groupby(daily["city_key"]).shift(-1)

    return daily, feats


def _models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


def train(df, verbose=True):
    """Train both models, keep the better one (by F1), save it. Returns metrics."""
    daily, feats = build_daily_table(df)
    data = daily.dropna(subset=feats + ["rain_tomorrow"]).copy()
    data["rain_tomorrow"] = data["rain_tomorrow"].astype(int)

    if data["rain_tomorrow"].nunique() < 2 or len(data) < 50:
        print("Not enough varied data to train the rain model.")
        return None

    # Time-based split: train on older 80% of days, test on newest 20%
    unique_dates = np.sort(data["date"].unique())
    cut = unique_dates[int(0.8 * len(unique_dates))]
    tr, te = data[data["date"] < cut], data[data["date"] >= cut]
    Xtr, ytr, Xte, yte = tr[feats], tr["rain_tomorrow"], te[feats], te["rain_tomorrow"]

    results, fitted = [], {}
    for name, m in _models().items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        results.append({
            "model": name,
            "accuracy": accuracy_score(yte, p),
            "precision": precision_score(yte, p, zero_division=0),
            "recall": recall_score(yte, p, zero_division=0),
            "f1": f1_score(yte, p, zero_division=0),
        })
        fitted[name] = m

    res = pd.DataFrame(results).set_index("model")
    base = max(yte.mean(), 1 - yte.mean())

    best = res["f1"].idxmax()
    best_model = fitted[best]
    best_model.fit(data[feats], data["rain_tomorrow"])  # refit on all data

    joblib.dump(
        {
            "model": best_model,
            "features": feats,
            "name": best,
            "metrics": res.round(3).to_dict("index"),
            "baseline": float(base),
        },
        MODEL_FILE,
    )

    if verbose:
        print("\n--- Rain prediction model (test on newest 20% of days) ---")
        print(res.round(3).to_string())
        print(f"Baseline (always predict majority class): accuracy {base:.3f}")
        print(f"Selected model: {best}\n")
    return res


def load_model():
    return joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None


def predict_rain_tomorrow(bundle, df, city_name):
    """Probability (0-100) of rain tomorrow, from the city's latest day."""
    if bundle is None:
        return None
    daily, _ = build_daily_table(df)
    c = daily[daily["city_key"] == city_name.strip().lower()]
    if c.empty:
        return None
    last = c.iloc[[-1]]
    X = last[bundle["features"]].fillna(c[bundle["features"]].mean())
    return float(bundle["model"].predict_proba(X)[0][1] * 100)