"""
weather_service.py

Fetches REAL location and weather data using Open-Meteo
(https://open-meteo.com) - a free, no-API-key-required weather API.

WHY THIS MATTERS:
This is what makes the app actually location-aware. Instead of a generic
simulated pattern, we pull real sunlight intensity (solar irradiance), real
wind speed, and real temperature for whatever city the user enters - for
BOTH the past 14 days (to train the model) and the next 2 days (to predict
tomorrow).

TWO API CALLS:
1. Geocoding - turns a city name (e.g. "Bengaluru") into latitude/longitude
2. Weather - given lat/lon, returns hourly temperature, solar irradiance,
   and wind speed for the past 14 days AND next 2 days in a single request
   (using Open-Meteo's `past_days` + `forecast_days` parameters)
"""

import requests
import pandas as pd


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def reverse_geocode(latitude: float, longitude: float) -> str:
    """
    Converts coordinates (e.g. from the browser's GPS) into a readable place
    name, using OpenStreetMap's free Nominatim reverse geocoding API.
    Uses maximum zoom precision and checks a wide set of locality field
    names (villages/hamlets get tagged inconsistently in OSM data - some
    have their own "village" tag, others only show up under "suburb" or
    "city_district"), so small localities have the best chance of matching
    their own name instead of a larger district.
    Falls back to plain coordinates if the lookup fails for any reason.
    """
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"format": "json", "lat": latitude, "lon": longitude, "zoom": 18, "addressdetails": 1},
            headers={"User-Agent": "Idea2Impact-GridPredictor-Hackathon/1.0"},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        address = data.get("address", {})

        # Check the widest reasonable set of "specific locality" field names
        # first, only falling back to broader administrative areas if none
        # of these are present for this location.
        locality = (
            address.get("hamlet") or address.get("village") or
            address.get("isolated_dwelling") or address.get("locality") or
            address.get("neighbourhood") or address.get("suburb") or
            address.get("quarter") or address.get("city_district") or
            address.get("town") or address.get("municipality") or
            address.get("city") or address.get("county", "")
        )
        state = address.get("state", "")
        country = address.get("country", "")
        label = ", ".join(part for part in [locality, state, country] if part)
        return label if label else f"({latitude:.4f}, {longitude:.4f})"
    except Exception:
        return f"({latitude:.4f}, {longitude:.4f})"


def geocode_city(city_name: str) -> dict:
    """
    Converts a place name into coordinates. Tries OpenStreetMap's Nominatim
    search first, since it covers small villages/localities far better than
    typical "major cities only" geocoders (it's the same full OSM database
    used successfully for reverse-geocoding above). Falls back to
    Open-Meteo's own geocoder only if Nominatim doesn't find anything.

    Returns dict: {name, country, admin1, latitude, longitude}
    Raises ValueError if the place can't be found by either service.
    """
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": city_name, "format": "json", "limit": 1, "addressdetails": 1},
            headers={"User-Agent": "Idea2Impact-GridPredictor-Hackathon/1.0"},
            timeout=10
        )
        response.raise_for_status()
        results = response.json()

        if results:
            top = results[0]
            address = top.get("address", {})
            display_name = (
                address.get("hamlet") or address.get("village") or
                address.get("town") or address.get("city") or
                address.get("suburb") or city_name
            )
            return {
                "name": display_name,
                "country": address.get("country", ""),
                "admin1": address.get("state", ""),
                "latitude": float(top["lat"]),
                "longitude": float(top["lon"]),
            }
    except Exception:
        pass  # fall through to the backup geocoder below

    # Backup: Open-Meteo's own geocoder (good for larger, well-known cities)
    response = requests.get(
        GEOCODING_URL,
        params={"name": city_name, "count": 1, "language": "en", "format": "json"},
        timeout=10
    )
    response.raise_for_status()
    data = response.json()
    results = data.get("results")

    if not results:
        raise ValueError(
            f"Couldn't find a location matching '{city_name}'. "
            f"Try including the nearest town/district name, or check the spelling."
        )

    top = results[0]
    return {
        "name": top.get("name"),
        "country": top.get("country", ""),
        "admin1": top.get("admin1", ""),
        "latitude": top["latitude"],
        "longitude": top["longitude"],
    }


def fetch_weather(latitude: float, longitude: float, past_days: int = 14, forecast_days: int = 2) -> pd.DataFrame:
    """
    Fetches hourly weather for the given coordinates:
    - temperature_2m       -> temperature in Celsius
    - shortwave_radiation  -> solar irradiance in W/m^2 (this IS sunlight
                              intensity - directly drives solar panel output)
    - wind_speed_10m       -> wind speed in km/h (drives wind turbine output)

    Returns a DataFrame with columns: timestamp, temperature_c, irradiance,
    wind_speed_kmh, is_forecast (True for rows that are today/future).
    """
    response = requests.get(
        WEATHER_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "hourly": "temperature_2m,shortwave_radiation,wind_speed_10m",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "auto",
        },
        timeout=10
    )
    response.raise_for_status()
    data = response.json()

    hourly = data["hourly"]
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"]),
        "temperature_c": hourly["temperature_2m"],
        "irradiance": hourly["shortwave_radiation"],
        "wind_speed_kmh": hourly["wind_speed_10m"],
    })

    df["hour"] = df["timestamp"].dt.hour
    # utc_offset_seconds tells us how far the LOCATION's local time is from
    # UTC. We need this separately because the timestamps above are already
    # in the location's local time (timezone=auto), but the server running
    # this app may be in a different timezone (e.g. UTC on Streamlit Cloud).
    # Without this, "what is 'tomorrow' right now" could be calculated wrong.
    df.attrs["utc_offset_seconds"] = data.get("utc_offset_seconds", 0)
    return df
