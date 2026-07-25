"""
generation_model.py

Turns REAL weather values (temperature, solar irradiance, wind speed) into
estimated electricity demand, solar generation, and wind generation - in
megawatts (MW) - so we have a consistent grid-scale unit to predict with.

WHY FORMULAS INSTEAD OF JUST GUESSING:
These aren't made-up numbers - they're standard, well-established formulas
used in real solar/wind engineering:

- SOLAR: panel output is roughly proportional to sunlight intensity
  (irradiance). Standard test conditions rate panels at 1000 W/m^2 = 100%
  rated output. So output_fraction = irradiance / 1000.

- WIND: turbine output follows a well-known "power curve" - below a
  cut-in speed, turbines produce nothing; between cut-in and rated speed,
  output rises with roughly the CUBE of wind speed (physics: power in
  wind ∝ speed^3); above rated speed, output is capped at 100%.

- DEMAND: no free public source for actual per-city electricity demand
  exists, so this is modeled as: a normal daily usage pattern (people use
  more power in mornings/evenings) PLUS extra load when it's hot (more AC
  use). This is a reasonable, explainable approximation grounded in real
  local temperature - not an arbitrary guess.
"""

import numpy as np
import pandas as pd


# ---- Impact calculation assumptions (disclosed clearly in the app UI) ----
# India's grid average emission factor is commonly cited around 0.71-0.82
# kg CO2 per kWh (source: CEA CO2 Baseline Database). We use 0.75 as a
# reasonable round mid-range estimate for illustrative purposes.
GRID_EMISSION_FACTOR_KG_PER_KWH = 0.75

# Illustrative average commercial/industrial electricity tariff in India
# (varies significantly by state and slab - this is a rough illustrative
# figure, clearly labeled as an assumption, not a live tariff lookup).
ILLUSTRATIVE_TARIFF_RS_PER_KWH = 7.0


def solar_mw_from_irradiance(irradiance: float, capacity_mw: float = 100) -> float:
    """Solar panel output scales near-linearly with sunlight intensity."""
    fraction = np.clip(irradiance / 1000.0, 0, 1.1)  # allow slight over-rating on very bright hours
    return round(min(fraction, 1.0) * capacity_mw, 2)


def wind_mw_from_speed(wind_speed_kmh: float, capacity_mw: float = 60) -> float:
    """
    Standard simplified wind turbine power curve.
    Cut-in speed: 10 km/h, Rated speed: 45 km/h, Cut-out speed: 90 km/h
    """
    speed = wind_speed_kmh
    cut_in, rated, cut_out = 10, 45, 90

    if speed < cut_in or speed >= cut_out:
        return 0.0
    if speed >= rated:
        return round(capacity_mw, 2)

    # Cubic ramp-up between cut-in and rated speed
    fraction = ((speed - cut_in) / (rated - cut_in)) ** 3
    return round(fraction * capacity_mw, 2)


def demand_mw_from_temp_and_hour(temperature_c: float, hour: int, base_capacity: float = 140) -> float:
    """
    Estimated demand = baseline daily usage curve + extra cooling load
    when it's hot. This models real behavior (AC use rises sharply above
    ~24C) using real local temperature, even though we don't have a public
    demand meter feed to pull from directly.
    """
    daily_pattern = (
        0.45
        + 0.15 * np.sin((hour - 6) / 24 * 2 * np.pi)
        + 0.18 * np.exp(-((hour - 19) ** 2) / 8)
        + 0.08 * np.exp(-((hour - 9) ** 2) / 6)
    )
    base_load = daily_pattern * base_capacity

    # Extra load from cooling (AC) once temperature exceeds a comfortable ~24C
    cooling_load = max(temperature_c - 24, 0) * 2.2

    return round(base_load + cooling_load, 2)


def compute_grid_values(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame with temperature_c, irradiance, wind_speed_kmh, hour,
    computes demand_mw, solar_mw, wind_mw, renewable_mw, net_mw for every row.
    """
    df = weather_df.copy()

    df["solar_mw"] = df["irradiance"].apply(solar_mw_from_irradiance)
    df["wind_mw"] = df["wind_speed_kmh"].apply(wind_mw_from_speed)
    df["demand_mw"] = df.apply(
        lambda row: demand_mw_from_temp_and_hour(row["temperature_c"], row["hour"]),
        axis=1
    )

    df["renewable_mw"] = df["solar_mw"] + df["wind_mw"]
    df["net_mw"] = df["renewable_mw"] - df["demand_mw"]

    return df


def calculate_impact(predictions: pd.DataFrame) -> dict:
    """
    Estimates the environmental and cost impact of the renewable generation
    that's actually usable to meet demand each hour (i.e. it can't count
    renewable output beyond what's needed that hour as "avoided" grid use
    for THAT hour, though real grids can export/store the extra - we keep
    this conservative and hour-by-hour for honesty).

    Returns a dict:
        {
            "renewable_used_mwh": total MW of renewable output actually
                offsetting demand across the day,
            "co2_avoided_kg": estimated CO2 avoided (kg) vs. that demand
                being met by average grid power instead,
            "cost_value_rs": illustrative rupee value of that avoided
                grid draw, at an assumed tariff
        }
    """
    renewable_used_per_hour = np.minimum(predictions["renewable_mw"], predictions["demand_mw"])
    renewable_used_mwh = renewable_used_per_hour.sum()  # 1 hour per row, so MW = MWh here

    renewable_used_kwh = renewable_used_mwh * 1000
    co2_avoided_kg = renewable_used_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH
    cost_value_rs = renewable_used_kwh * ILLUSTRATIVE_TARIFF_RS_PER_KWH

    return {
        "renewable_used_mwh": round(renewable_used_mwh, 1),
        "co2_avoided_kg": round(co2_avoided_kg, 1),
        "cost_value_rs": round(cost_value_rs, 0),
    }
