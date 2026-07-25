# ⚡ Grid Load & Renewable Mismatch Predictor

**Idea2Impact 2026 · Theme: Clean & Green Technology · Renewable Energy**

## Problem

Grids with high solar/wind penetration face a mismatch between *when*
renewable power is generated and *when* people actually need it. Solar
peaks at midday when demand is often lower, then drops off in the evening
right as demand peaks (the well-known "duck curve" problem). This causes
wasted renewable generation during the day and strain/blackout risk in the
evening. Most people and small businesses have no easy way to see this
mismatch coming for their own location and plan around it.

## Solution

This app lets a user enter **any city**, pulls **real live weather data**
for that location, and uses a machine learning model to **predict
tomorrow's hour-by-hour surplus/shortage** between renewable generation and
electricity demand — then converts that into plain-English, actionable
recommendations (e.g., "run heavy appliances between 10:00-15:00 when
there's a predicted surplus").

## Data Sources (be upfront about this in judging)

- **Solar & wind generation** are derived from **real, live weather data**
  (actual sunlight intensity / solar irradiance and wind speed) for the
  user's chosen location, fetched from the Open-Meteo API - a free, public
  weather API. These are converted to power output using standard, real
  formulas used in solar/wind engineering (irradiance -> panel output;
  wind speed -> turbine power curve).
- **Electricity demand** has no free public real-time per-city source
  anywhere (utility-level demand data requires registered access), so it
  is *modeled*: a typical daily usage curve (higher in mornings/evenings)
  plus extra load driven by **real local temperature** (hotter hours ->
  more AC use). This is disclosed clearly in the app UI itself.

## AI Approach

- **Model**: Random Forest Regression (scikit-learn), trained separately
  for demand, solar output, and wind output.
- **Features**: hour of day (cyclical sin/cos encoding), real temperature,
  real solar irradiance, real wind speed.
- **Training data**: the last 14 days of real weather for the chosen
  location, converted into historical demand/solar/wind values.
- **Prediction**: the trained model is applied to tomorrow's real weather
  forecast for that same location - genuinely new, unseen input, not a
  repeat of the training data.
- **Output**: predicted hourly demand/solar/wind -> net balance -> surplus
  or shortage classification -> generated recommendations.
- **Self-checking accuracy**: the app backtests its own model - training on
  all days except the most recent, "predicting" that day, and comparing
  against what actually happened - to show a real, checkable accuracy
  percentage rather than asking users to trust it blindly.
- **Impact calculator**: converts predicted renewable usage into estimated
  CO2 emissions avoided and cost value, using disclosed assumption figures
  (grid average emission factor, illustrative tariff).

## Tech Stack

- Python
- Streamlit (dashboard/UI)
- scikit-learn (ML model)
- Plotly (charts)
- pandas / numpy (data handling)
- Open-Meteo API (real weather + geocoding, no API key required)

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How It Was Deployed

Deployed via Streamlit Community Cloud (share.streamlit.io): repo connected
directly, app.py set as the entry point, requirements.txt auto-installed.

## Files

- weather_service.py - fetches real location + weather data (Open-Meteo)
- generation_model.py - converts real weather into demand/solar/wind MW values
- predictor.py - trains the ML model and generates predictions + recommendations
- app.py - Streamlit dashboard tying it all together
- requirements.txt - dependencies
