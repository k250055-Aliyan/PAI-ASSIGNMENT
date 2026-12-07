"""
City Guard - City Weather, Storm & Seismic Alert System (PAI project)

Offline version: NO live APIs. Includes an ML rain-prediction model (model.py).
Weather data comes from pakistan_weather_dataset.csv (15 Pakistani cities, 2022-2024).
Optional earthquake data comes from a Kaggle earthquake CSV.
"""
import os
import sys
import difflib
from datetime import datetime

import numpy as np
import pandas as pd

import model as rain_ml

DATA_DIR = "data"
DATASET_NAME = "pakistan_weather_dataset.csv"
QUAKE_CSV = os.path.join(DATA_DIR, "earthquakes.csv")   # optional
HISTORY_CSV = "weather_history.csv"
QUAKE_LOG_CSV = "earthquake_log.csv"
REPORT_TXT = "report.txt"

RAIN_MM = 1.0                      # rainfall_mm at/above this = rainy day
HEAVY_RAIN_MM = 25.0               # heavy rain alert threshold
HIGH_WIND_KMH = 45.0               # high wind alert threshold
LOW_VISIBILITY_KM = 2.0            # dense fog / low visibility threshold


# ---------------------------------------------------------------- loading
def _resolve_weather_path():
    for path in (DATASET_NAME, os.path.join(DATA_DIR, DATASET_NAME)):
        if os.path.isfile(path):
            return path
    sys.exit(
        f"Could not find '{DATASET_NAME}'.\n"
        f"Put '{DATASET_NAME}' in the same folder as main.py or inside ./{DATA_DIR}/"
    )


def load_weather():
    """Load the Pakistan weather CSV."""
    path = _resolve_weather_path()
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    needed = {
        "date", "city", "province", "latitude", "longitude",
        "max_temp_c", "min_temp_c", "humidity_pct",
        "wind_speed_kmh", "rainfall_mm", "rain_today",
    }
    missing = needed - set(df.columns)
    if missing:
        sys.exit(f"Dataset is missing expected columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    df = df.dropna(subset=["date", "city"]).copy()
    df["city_key"] = df["city"].str.strip().str.lower()
    return df.sort_values(["city_key", "date"]).reset_index(drop=True)


def load_quakes(path=QUAKE_CSV):
    """Optional: Kaggle earthquake CSV (needs Latitude, Longitude, Magnitude)."""
    if not os.path.exists(path):
        return None
    q = pd.read_csv(path)
    q.columns = [c.strip().lower() for c in q.columns]
    if not {"latitude", "longitude", "magnitude"} <= set(q.columns):
        print("Earthquake CSV ignored: needs latitude, longitude, magnitude columns.")
        return None
    return q.dropna(subset=["latitude", "longitude", "magnitude"])


# ------------------------------------------------------- Step 1: city lookup
def city_to_coordinates(df, city_name):
    """Returns (lat, lon, region_label, matched_name) or None."""
    key = city_name.strip().lower()
    rows = df[df["city_key"] == key]
    if rows.empty:
        return None
    r = rows.iloc[0]
    region = f"{r['province']}, Pakistan"
    return float(r["latitude"]), float(r["longitude"]), region, r["city"]


def suggest_cities(df, city_name, n=3):
    return difflib.get_close_matches(
        city_name.strip().lower(), df["city_key"].unique(), n=n, cutoff=0.5
    )


def _derive_condition(row):
    """Build a readable weather condition label from numeric columns."""
    rain = row["rainfall_mm"]
    wind = row["wind_speed_kmh"]
    cloud = row.get("cloud_cover_pct", 0)
    vis = row.get("visibility_km", 10)

    if rain >= HEAVY_RAIN_MM:
        return f"Heavy Rain ({rain:.1f} mm)"
    if rain >= RAIN_MM or row.get("rain_today", 0) == 1:
        return f"Rain ({rain:.1f} mm)"
    if wind >= HIGH_WIND_KMH:
        return f"Windy ({wind:.0f} km/h)"
    if vis <= LOW_VISIBILITY_KM:
        return f"Fog / Low Visibility ({vis:.1f} km)"
    if cloud >= 70:
        return "Mostly Cloudy"
    if cloud >= 35:
        return "Partly Cloudy"
    return "Clear / Sunny"


# -------------------------------------------- Step 2: last 7 days of weather
def get_7day_summary(df, city_name):
    """List of tuples: [(date, temp_max, rain_chance, condition)] for the
    7 most recent days in the dataset for this city."""
    c = df[df["city_key"] == city_name.strip().lower()].sort_values("date").tail(7)
    days = []
    for _, r in c.iterrows():
        rainy = (r["rainfall_mm"] >= RAIN_MM) or (r.get("rain_today", 0) == 1)
        cond = _derive_condition(r)
        days.append((r["date"], float(r["max_temp_c"]), 100 if rainy else 0, cond))
    return days


# ------------------------------------------------------ Step 3: storm alerts
def check_storm_alerts(df, city_name, last_n_days=7):
    """Rule-based severe weather alerts from rainfall, wind, visibility, and pressure."""
    c = df[df["city_key"] == city_name.strip().lower()].sort_values("date").tail(last_n_days)
    alerts = []
    for _, r in c.iterrows():
        rain = r["rainfall_mm"]
        wind = r["wind_speed_kmh"]
        vis = r.get("visibility_km", 10)
        p_drop = r.get("pressure_change_24h", 0)

        if rain >= HEAVY_RAIN_MM and wind >= HIGH_WIND_KMH:
            alerts.append((r["date"], f"Severe Thunderstorm / Squall ({rain:.1f} mm, {wind:.0f} km/h)"))
        elif rain >= HEAVY_RAIN_MM:
            alerts.append((r["date"], f"Heavy Rain / Flood Watch ({rain:.1f} mm)"))
        if wind >= HIGH_WIND_KMH:
            alerts.append((r["date"], f"High Wind Warning ({wind:.0f} km/h)"))
        if vis <= LOW_VISIBILITY_KM:
            alerts.append((r["date"], f"Dense Fog / Low Visibility ({vis:.1f} km)"))
        if p_drop <= -6.0:
            alerts.append((r["date"], f"Sharp Pressure Drop ({p_drop:+.1f} hPa - Storm Risk)"))
    return sorted(set(alerts))


# --------------------------------------------------- Step 4: seismic activity
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2 +
         np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def check_earthquake_activity(quakes, lat, lon, radius_km=300):
    """Earthquakes (mag >= 2.5) within radius, from the Kaggle CSV."""
    if quakes is None:
        return None
    q = quakes[quakes["magnitude"] >= 2.5].copy()
    q["distance_km"] = haversine_km(lat, lon, q["latitude"].values, q["longitude"].values)
    return q[q["distance_km"] <= radius_km].sort_values("magnitude", ascending=False)


def seismic_risk(near):
    if near is None or near.empty:
        return "NONE"
    if ((near["magnitude"] >= 5.0) & (near["distance_km"] < 100)).any():
        return "HIGH"
    if near["magnitude"].between(3.0, 4.9).any():
        return "LOW"
    return "NONE"


# ------------------------------------------------- overall risk (proposal rules)
def overall_risk(days, alerts, quake_level, near):
    rainy = sum(1 for d in days if d[2] > 60)
    severe = any(
        any(w in a[1].lower() for w in ("thunder", "heavy rain", "squall"))
        for a in alerts
    )
    big_quake = near is not None and not near.empty and (near["magnitude"] > 5.0).any()
    if severe or rainy >= 3 or big_quake or quake_level == "HIGH":
        return "HIGH"
    if rainy >= 1 or alerts or quake_level == "LOW":
        return "MEDIUM"
    return "LOW"


# --------------------------------------------------- Step 5: data storage
def append_csv(path, frame):
    frame.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def log_search(city, country, days, alerts, risk, near):
    temps = [d[1] for d in days]
    row = pd.DataFrame([{
        "searched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "city": city, "country": country,
        "avg_temp": round(float(np.mean(temps)), 1),
        "max_temp": max(temps), "min_temp": min(temps),
        "rain_chance_pct": round(100 * sum(d[2] > 60 for d in days) / len(days), 1),
        "alerts": len(alerts), "risk": risk,
    }])
    append_csv(HISTORY_CSV, row)
    if near is not None and not near.empty:
        out = near.head(20).copy()
        out.insert(0, "city", city)
        out.insert(0, "searched_at", row.iloc[0]["searched_at"])
        append_csv(QUAKE_LOG_CSV, out)


# ------------------------------------------- Step 6: analysis (Pandas/Numpy)
def analyze_days(days):
    d = pd.DataFrame(days, columns=["date", "temp_max", "rain_chance", "condition"])
    return {
        "avg_rain": d["rain_chance"].mean(),
        "rainy_days": int((d["rain_chance"] > 60).sum()),
        "max_temp": np.max(d["temp_max"]),
        "min_temp": np.min(d["temp_max"]),
        "avg_temp": np.mean(d["temp_max"]),
    }


def history_dashboard():
    if not os.path.exists(HISTORY_CSV):
        return ""
    h = pd.read_csv(HISTORY_CSV)
    return (f"Searches so far: {len(h)} | Most searched: {h['city'].mode()[0]} | "
            f"Avg rain chance across searches: {h['rain_chance_pct'].mean():.1f}%")


# ------------------------------------------------- Step 7: report generation
def build_report(city, country, days, stats, alerts, quake_level, near, risk, ml_prob=None):
    L = []
    L.append("=" * 62)
    L.append(f" CITY GUARD REPORT - {city}, {country}")
    L.append(f" Generated: {datetime.now():%Y-%m-%d %H:%M}")
    L.append("=" * 62)
    L.append("\nLast 7 days of weather (Pakistan Weather Dataset)")
    L.append(f"{'Date':<12}{'Max Temp':<10}{'Rain?':<8}Condition")
    for date, t, rain, cond in days:
        L.append(f"{str(date):<12}{t:<10.1f}{'Yes' if rain > 60 else 'No':<8}{cond}")
    L.append(f"\nAvg max temp: {stats['avg_temp']:.1f} C | "
             f"Hottest: {stats['max_temp']:.1f} C | Coolest: {stats['min_temp']:.1f} C")
    L.append(f"Rainy days: {stats['rainy_days']}/{len(days)} "
             f"({stats['avg_rain']:.0f}% of days)")
    L.append("\nStorm / severe weather alerts")
    if alerts:
        for date, text in alerts:
            L.append(f"  ! {date}: {text}")
    else:
        L.append("  None found.")
    L.append("\nSeismic activity (within 300 km)")
    if near is None:
        L.append("  Earthquake dataset not loaded - skipped.")
    elif near.empty:
        L.append("  No earthquakes (mag >= 2.5) found.")
    else:
        L.append(f"  {len(near)} earthquakes. Strongest: M{near['magnitude'].iloc[0]:.1f} "
                 f"at {near['distance_km'].iloc[0]:.0f} km. Seismic risk: {quake_level}")
    L.append("\nML prediction (rain tomorrow)")
    if ml_prob is None:
        L.append("  Model not available.")
    else:
        L.append(f"  Chance of rain tomorrow: {ml_prob:.0f}% "
                 f"({'RAIN LIKELY' if ml_prob >= 50 else 'rain unlikely'})")
    L.append("\nSummary")
    L.append(f"  Rain expected/recorded this week? {'YES' if stats['rainy_days'] else 'NO'}")
    L.append(f"  Storm/thunder warning?            {'YES' if alerts else 'NO'}")
    L.append(f"\n  OVERALL RISK LEVEL: {risk}")
    L.append("\nNote: earthquakes cannot be predicted; this shows past activity only.")
    return "\n".join(L)


# ------------------------------------------------------------------- CLI
def run_city(df, quakes, city_name, bundle=None):
    info = city_to_coordinates(df, city_name)
    if info is None:
        print(f"City '{city_name}' not found in dataset.")
        s = suggest_cities(df, city_name)
        if s:
            print("Did you mean:", ", ".join(x.title() for x in s))
        return
    lat, lon, country, name = info
    print("Analyzing weather data...")
    days = get_7day_summary(df, name)
    alerts = check_storm_alerts(df, name)
    near = check_earthquake_activity(quakes, lat, lon)
    q_level = seismic_risk(near)
    stats = analyze_days(days)
    risk = overall_risk(days, alerts, q_level, near)
    ml_prob = rain_ml.predict_rain_tomorrow(bundle, df, name)

    report = build_report(name, country, days, stats, alerts, q_level, near, risk, ml_prob)
    print("\n" + report + "\n")
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report)
    log_search(name, country, days, alerts, risk, near)
    dash = history_dashboard()
    if dash:
        print(dash)


def main():
    df = load_weather()
    quakes = load_quakes()
    cities = sorted(df["city"].unique())
    print(f"Loaded {len(df):,} weather records for {len(cities)} Pakistani cities.")
    if quakes is None:
        print("(No earthquake CSV found - seismic section will be skipped.)")
    bundle = rain_ml.load_model()
    if bundle is None:
        print("Training rain prediction model (first run only)...")
        rain_ml.train(df)
        bundle = rain_ml.load_model()
    while True:
        city = input("\nEnter City Name ('list' for cities, 'retrain' to retrain model, 'q' to quit): ").strip()
        if city.lower() in ("q", "quit", "exit"):
            break
        if city.lower() == "list":
            print("Available cities:", ", ".join(cities))
        elif city.lower() == "retrain":
            rain_ml.train(df)
            bundle = rain_ml.load_model()
        elif city:
            run_city(df, quakes, city, bundle)


if __name__ == "__main__":
    main()