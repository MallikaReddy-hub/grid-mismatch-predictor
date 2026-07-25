"""
app.py

The Streamlit dashboard - what users (and judges) actually see and interact
with.

STRUCTURE:
1. A simple sign-in gate (any name works - not real authentication, just a
   clean "app-like" entry point, since real user accounts/database auth are
   out of scope for a hackathon timeframe).
2. The live prediction dashboard:
   - user picks manual city entry OR real browser-based current location
   - real weather (temperature, solar irradiance, wind speed) is fetched
     for the past 14 days + next 2 days
   - AI model trains on the past 14 days and predicts tomorrow using
     tomorrow's real forecasted weather
   - shows historical trend, tomorrow's prediction, surplus/shortage
     highlighting, recommendations, model accuracy, and CO2/cost impact

HOW TO RUN LOCALLY:
    streamlit run app.py

HOW TO DEPLOY:
    Push this folder to a public GitHub repo, then deploy via
    https://share.streamlit.io with app.py as the entry point.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

try:
    from streamlit_geolocation import streamlit_geolocation
    GEOLOCATION_AVAILABLE = True
except ImportError:
    GEOLOCATION_AVAILABLE = False

from weather_service import geocode_city, fetch_weather, reverse_geocode
from generation_model import (
    compute_grid_values,
    calculate_impact,
    GRID_EMISSION_FACTOR_KG_PER_KWH,
    ILLUSTRATIVE_TARIFF_RS_PER_KWH,
)
from predictor import train_and_predict, generate_recommendations, backtest_accuracy


st.set_page_config(
    page_title="Grid Load & Renewable Mismatch Predictor",
    page_icon="⚡",
    layout="wide"
)

# ---------------------------------------------------------------------------
# SIGN-IN GATE
# This is NOT real security/authentication - there's no account database or
# password check. It's a lightweight, honest "enter your name" gate that
# gives the app a clean, app-like entry point and lets ANY user (not one
# fixed demo account) get in and see their name reflected in the app.
# Real user accounts would need a backend + database, out of scope here.
# ---------------------------------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("⚡ Grid Load & Renewable Mismatch Predictor")
    st.caption("Idea2Impact 2026 · Clean & Green Technology · Renewable Energy")

    with st.form("login_form"):
        name = st.text_input("Enter your name to continue")
        submitted = st.form_submit_button("Enter App", type="primary")

    if submitted:
        if name.strip():
            st.session_state.logged_in = True
            st.session_state.user_name = name.strip()
            st.rerun()
        else:
            st.error("Please enter a name to continue.")

    st.stop()

# ---------------------------------------------------------------------------
# MAIN APP (only reached after login)
# ---------------------------------------------------------------------------
st.title("⚡ Grid Load & Renewable Mismatch Predictor")
st.caption(f"Welcome, {st.session_state.user_name} · Predicts tomorrow's hourly surplus/shortage between "
           f"electricity demand and renewable (solar + wind) generation for any location.")

# ---------------------------------------------------------------------------
# LIVE PREDICTION DASHBOARD
# ---------------------------------------------------------------------------
location_mode = st.radio(
    "How do you want to set your location?",
    ["Enter city manually", "Use my current location"],
    horizontal=True
)

if "location" not in st.session_state:
    st.session_state.location = None

if location_mode == "Enter city manually":
    city_input = st.text_input("Enter a city", value="Bengaluru")
    run_button = st.button("Predict Grid Balance", type="primary")

    if run_button or (st.session_state.location is None and st.session_state.get("location_mode_used") != "current"):
        try:
            with st.spinner(f"Locating '{city_input}' and fetching real weather data..."):
                location = geocode_city(city_input)
                weather_df = fetch_weather(location["latitude"], location["longitude"],
                                            past_days=14, forecast_days=2)
            st.session_state.location = location
            st.session_state.weather_df = weather_df
            st.session_state.location_mode_used = "manual"
        except Exception as e:
            st.error(f"Couldn't fetch data for '{city_input}': {e}")
            st.stop()

else:  # "Use my current location"
    if not GEOLOCATION_AVAILABLE:
        st.warning(
            "The `streamlit-geolocation` package isn't installed, so current-location "
            "detection isn't available. Run `pip install streamlit-geolocation` and "
            "restart the app, or use manual city entry instead."
        )
        st.stop()

    st.caption("Click the button and allow location access when your browser asks.")
    coords = streamlit_geolocation()

    if coords and coords.get("latitude") is not None:
        try:
            with st.spinner("Fetching real weather data for your current location..."):
                place_name = reverse_geocode(coords["latitude"], coords["longitude"])
                weather_df = fetch_weather(coords["latitude"], coords["longitude"],
                                            past_days=14, forecast_days=2)
            st.session_state.location = {
                "name": place_name, "admin1": "", "country": "",
                "latitude": coords["latitude"], "longitude": coords["longitude"],
            }
            st.session_state.weather_df = weather_df
            st.session_state.location_mode_used = "current"
        except Exception as e:
            st.error(f"Couldn't fetch data for your current location: {e}")
            st.stop()
    elif st.session_state.location is None:
        st.info("Waiting for location access — click the location button above.")
        st.stop()

if st.session_state.location is None:
    st.stop()

location = st.session_state.location
weather_df = st.session_state.weather_df

extra = ", ".join(part for part in [location.get('admin1', ''), location.get('country', '')] if part)
place_label = f"{location['name']}, {extra}" if extra else location['name']
st.success(f"📍 Showing prediction for **{place_label}**")

# Use the LOCATION's local time (not the server's time) so "tomorrow"
# means tomorrow in that city, regardless of where this is hosted.
utc_offset_seconds = weather_df.attrs.get("utc_offset_seconds", 0)
now = (pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(seconds=utc_offset_seconds)).floor("h")
historical_weather = weather_df[weather_df["timestamp"] < now].copy()
future_weather = weather_df[weather_df["timestamp"] >= now].copy()

# Only want ONE full day (24 hours) of "tomorrow"
tomorrow_start = future_weather["timestamp"].min().normalize() + pd.Timedelta(days=1)
tomorrow_weather = future_weather[
    (future_weather["timestamp"] >= tomorrow_start) &
    (future_weather["timestamp"] < tomorrow_start + pd.Timedelta(days=1))
].reset_index(drop=True)

if len(historical_weather) < 24 or len(tomorrow_weather) < 20:
    st.warning(
        "Not enough historical or forecast data returned for this location to "
        "build a reliable prediction. Try a different (usually larger) nearby city."
    )
    st.stop()

historical_grid = compute_grid_values(historical_weather)
predictions = train_and_predict(historical_grid, tomorrow_weather)
recommendations = generate_recommendations(predictions)

# ---- Historical context ----
st.subheader(f"📊 Last {historical_grid['timestamp'].dt.date.nunique()} Days: Demand vs Renewable Generation")
hist_fig = go.Figure()
hist_fig.add_trace(go.Scatter(
    x=historical_grid["timestamp"], y=historical_grid["demand_mw"],
    name="Estimated Demand (MW)", line=dict(color="#EF553B")
))
hist_fig.add_trace(go.Scatter(
    x=historical_grid["timestamp"], y=historical_grid["renewable_mw"],
    name="Renewable Generation (MW)", line=dict(color="#00CC96")
))
hist_fig.update_layout(
    height=350, margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)
st.plotly_chart(hist_fig, use_container_width=True)

# ---- Tomorrow's prediction ----
st.subheader(f"🔮 AI Prediction: Tomorrow's Hourly Grid Balance ({place_label})")
pred_fig = go.Figure()
pred_fig.add_trace(go.Bar(
    x=predictions["hour"], y=predictions["demand_mw"],
    name="Predicted Demand", marker_color="#EF553B", opacity=0.7
))
pred_fig.add_trace(go.Bar(
    x=predictions["hour"], y=predictions["renewable_mw"],
    name="Predicted Renewable Generation", marker_color="#00CC96", opacity=0.7
))
pred_fig.update_layout(
    barmode="group", height=380, xaxis_title="Hour of Day", yaxis_title="MW",
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)
st.plotly_chart(pred_fig, use_container_width=True)

net_fig = go.Figure()
colors = ["#00CC96" if s == "Surplus" else "#EF553B" for s in predictions["status"]]
net_fig.add_trace(go.Bar(
    x=predictions["hour"], y=predictions["net_mw"],
    marker_color=colors, name="Net Balance"
))
net_fig.add_hline(y=0, line_dash="dash", line_color="gray")
net_fig.update_layout(
    height=300, xaxis_title="Hour of Day", yaxis_title="Net MW (positive = surplus)",
    margin=dict(l=10, r=10, t=30, b=10), showlegend=False
)
st.plotly_chart(net_fig, use_container_width=True)

# ---- Summary metrics ----
col1, col2, col3 = st.columns(3)
col1.metric("Surplus Hours Predicted", f"{(predictions['status'] == 'Surplus').sum()} hrs")
col2.metric("Shortage Hours Predicted", f"{(predictions['status'] == 'Shortage').sum()} hrs")
col3.metric("Peak Shortage", f"{predictions['net_mw'].min():.1f} MW")

# ---- Recommendations ----
st.subheader("💡 AI Recommendations")
for rec in recommendations:
    st.success(rec)

# ---- Model Accuracy ----
st.subheader("🎯 Model Accuracy Check")
accuracy = backtest_accuracy(historical_grid)
if accuracy:
    st.caption(
        "To show this isn't a guess: the model was trained on all days except "
        "the most recent one, asked to 'predict' that day, and checked against "
        "what actually happened."
    )
    acc_col1, acc_col2, acc_col3, acc_col4 = st.columns(4)
    acc_col1.metric("Demand Accuracy", f"{accuracy['demand_mw']}%")
    acc_col2.metric("Solar Accuracy", f"{accuracy['solar_mw']}%")
    acc_col3.metric("Wind Accuracy", f"{accuracy['wind_mw']}%")
    acc_col4.metric("Overall", f"{accuracy['overall']}%")
else:
    st.caption("Not enough historical days available yet to run an accuracy backtest.")

# ---- CO2 & Cost Impact ----
st.subheader("🌍 Estimated Environmental & Cost Impact")
impact = calculate_impact(predictions)
st.caption(
    f"Based on the predicted renewable power actually used to meet demand "
    f"tomorrow, assuming a grid average emission factor of "
    f"{GRID_EMISSION_FACTOR_KG_PER_KWH} kg CO2/kWh and an illustrative "
    f"tariff of ₹{ILLUSTRATIVE_TARIFF_RS_PER_KWH}/kWh — both disclosed "
    f"assumptions, not live figures."
)
impact_col1, impact_col2, impact_col3 = st.columns(3)
impact_col1.metric("Renewable Energy Used", f"{impact['renewable_used_mwh']} MWh")
impact_col2.metric("CO₂ Avoided", f"{impact['co2_avoided_kg']:,.0f} kg")
impact_col3.metric("Estimated Value", f"₹{impact['cost_value_rs']:,.0f}")

# ---- Raw prediction table ----
with st.expander("See full hourly prediction table"):
    st.dataframe(
        predictions[["hour", "demand_mw", "solar_mw", "wind_mw", "renewable_mw", "net_mw", "status"]],
        use_container_width=True, hide_index=True
    )

st.divider()
