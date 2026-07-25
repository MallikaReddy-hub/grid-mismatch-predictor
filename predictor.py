"""
predictor.py

This is the AI core of the project.

WHAT IT LEARNS:
Using the past 14 days of REAL weather (temperature, sunlight intensity,
wind speed) and the grid values computed from them (demand/solar/wind), a
Random Forest model learns the relationship between "weather + time of day"
and "how much power was demanded / generated".

WHY THIS IS GENUINE MACHINE LEARNING (not just a formula lookup):
Solar and wind values are close to formula-based, but DEMAND depends on a
noisier mix of temperature and time-of-day patterns. The model learns this
relationship from real historical examples rather than being told the
formula directly - and the same trained model is then applied to a NEW,
unseen input: tomorrow's actual weather forecast for that location.

HOW PREDICTION WORKS:
1. Train on the past 14 days: features = [hour_sin, hour_cos, temperature,
   irradiance, wind_speed] -> targets = [demand_mw, solar_mw, wind_mw]
2. Take tomorrow's REAL forecasted weather (from the weather API) as new
   input features
3. Predict demand/solar/wind for each hour of tomorrow
4. Calculate net balance and flag surplus/shortage hours
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


FEATURE_COLUMNS = ["hour_sin", "hour_cos", "temperature_c", "irradiance", "wind_speed_kmh"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds cyclical hour encoding (so hour 23 and hour 0 are understood as
    close together) alongside the real weather columns.
    """
    features = pd.DataFrame()
    features["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    features["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    features["temperature_c"] = df["temperature_c"]
    features["irradiance"] = df["irradiance"]
    features["wind_speed_kmh"] = df["wind_speed_kmh"]
    return features


def train_and_predict(historical_df: pd.DataFrame, future_weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Trains 3 Random Forest models (demand, solar, wind) on historical
    (weather -> grid value) examples, then predicts values for each row of
    `future_weather_df` (tomorrow's real forecasted weather).

    Returns a DataFrame with timestamp, hour, predicted demand_mw, solar_mw,
    wind_mw, renewable_mw, net_mw, and status ("Surplus"/"Shortage").
    """
    X_train = build_features(historical_df)

    models = {}
    for target in ["demand_mw", "solar_mw", "wind_mw"]:
        model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
        model.fit(X_train, historical_df[target])
        models[target] = model

    X_future = build_features(future_weather_df)

    predictions = pd.DataFrame({
        "timestamp": future_weather_df["timestamp"].values,
        "hour": future_weather_df["hour"].values,
    })
    for target, model in models.items():
        predictions[target] = model.predict(X_future).round(2)
        predictions[target] = predictions[target].clip(lower=0)  # power can't be negative

    predictions["renewable_mw"] = (predictions["solar_mw"] + predictions["wind_mw"]).round(2)
    predictions["net_mw"] = (predictions["renewable_mw"] - predictions["demand_mw"]).round(2)
    predictions["status"] = predictions["net_mw"].apply(lambda x: "Surplus" if x > 0 else "Shortage")

    return predictions


def generate_recommendations(predictions: pd.DataFrame) -> list[str]:
    """
    Turns raw hourly surplus/shortage predictions into plain-English,
    actionable advice.
    """
    recs = []

    surplus_hours = predictions[predictions["status"] == "Surplus"]["hour"].tolist()
    shortage_hours = predictions[predictions["status"] == "Shortage"]["hour"].tolist()

    if surplus_hours:
        blocks = []
        block = [surplus_hours[0]]
        for h in surplus_hours[1:]:
            if h == block[-1] + 1:
                block.append(h)
            else:
                blocks.append(block)
                block = [h]
        blocks.append(block)

        for block in blocks:
            start, end = block[0], block[-1]
            recs.append(
                f"Surplus renewable power expected between {start:02d}:00-{(end + 1) % 24:02d}:00. "
                f"Good window to run high-energy appliances (washing machine, EV charging, "
                f"water heating, industrial equipment)."
            )

    if shortage_hours:
        peak_shortage_hour = int(predictions.loc[predictions["net_mw"].idxmin(), "hour"])
        recs.append(
            f"Tightest shortage expected around {peak_shortage_hour:02d}:00 - "
            f"consider shifting non-essential heavy loads away from this time, or rely "
            f"more on stored/grid backup power."
        )

    if not recs:
        recs.append("Renewable generation is expected to closely match demand throughout the day.")

    return recs


def backtest_accuracy(historical_grid: pd.DataFrame) -> dict | None:
    """
    Tests the model's OWN reliability: trains on all historical days except
    the most recent one, "predicts" that most recent day, then compares the
    prediction against what actually happened (which we already know, since
    it's history). This gives an honest, checkable accuracy number instead
    of just asking the user to trust the model blindly.

    Returns a dict like:
        {"demand_mw": 91.4, "solar_mw": 87.2, "wind_mw": 74.8, "overall": 84.5}
    (percentage accuracy, i.e. 100 - mean absolute percentage error)
    or None if there isn't enough historical data (need at least 2 distinct days).
    """
    dates = historical_grid["timestamp"].dt.date
    unique_dates = sorted(dates.unique())

    if len(unique_dates) < 2:
        return None

    last_date = unique_dates[-1]
    train_df = historical_grid[dates < last_date].reset_index(drop=True)
    test_df = historical_grid[dates == last_date].reset_index(drop=True)

    if len(train_df) < 24 or len(test_df) < 20:
        return None

    X_train = build_features(train_df)
    X_test = build_features(test_df)

    accuracies = {}
    for target in ["demand_mw", "solar_mw", "wind_mw"]:
        model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
        model.fit(X_train, train_df[target])
        predicted = model.predict(X_test)
        actual = test_df[target].values

        # Mean Absolute Percentage Error, guarding against divide-by-zero
        # (solar/wind can legitimately be 0 at night)
        denom = np.where(actual == 0, 1, actual)
        mape = np.mean(np.abs((actual - predicted) / denom)) * 100
        accuracy = max(0, 100 - mape)
        accuracies[target] = round(accuracy, 1)

    accuracies["overall"] = round(np.mean(list(accuracies.values())), 1)
    return accuracies
