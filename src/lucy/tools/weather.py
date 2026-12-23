"""Weather forecast tool using Open-Meteo (free, no API key).

Two HTTP calls: city name -> coordinates (geocoding), then coordinates -> forecast.
"""

from datetime import date

import httpx
from langchain_core.tools import tool

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = 10.0

# WMO weather codes -> words (subset; see open-meteo.com/en/docs)
_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    80: "light showers",
    81: "showers",
    82: "violent showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with hail",
}


# Short names people use that the geocoder does not know.
_ALIASES = {
    "kl": "Kuala Lumpur",
    "jb": "Johor Bahru",
    "pj": "Petaling Jaya",
    "kk": "Kota Kinabalu",
    "kb": "Kota Bharu",
    "kt": "Kuala Terengganu",
}


def _client() -> httpx.Client:
    # A function so tests can replace it with a fake transport.
    return httpx.Client(timeout=TIMEOUT)


def rain_word(chance: float) -> str:
    """The conclusion in words: the model read "5% chance" as "yes, it will rain"."""
    return "likely dry" if chance < 30 else "rain likely" if chance >= 60 else "rain possible"


def fetch_forecast(city: str, days: int) -> str:
    city = _ALIASES.get(city.strip().lower(), city)
    with _client() as http:
        geo = http.get(GEOCODE_URL, params={"name": city, "count": 1}).raise_for_status()
        results = geo.json().get("results")
        if not results:
            return (
                f"Error: no place called '{city}' was found. Retry with the full city name, "
                "not an abbreviation (e.g. 'Kuala Lumpur', not 'KL')."
            )
        place = results[0]

        fc = http.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max,precipitation_sum",
                "timezone": "auto",
                "forecast_days": days,
            },
        ).raise_for_status()
        d = fc.json()["daily"]

    lines = [f"Forecast for {place['name']}, {place.get('country', '')}:"]
    for i, day in enumerate(d["time"]):
        # With the weekday: without it, the model read "Saturday" from the wrong line.
        lines.append(
            f"- {date.fromisoformat(day):%a} {day}: {_CODES.get(d['weather_code'][i], 'unknown')}, "
            f"{d['temperature_2m_min'][i]:.0f}-{d['temperature_2m_max'][i]:.0f}°C, "
            f"rain chance {d['precipitation_probability_max'][i]}% "
            f"({rain_word(d['precipitation_probability_max'][i] or 0)}), "
            f"rain {d['precipitation_sum'][i]} mm"
        )
    if days < 7:  # the model took the last line for "Sunday" when Sunday was not in the list
        lines.append(f"(Only {days} days. For a later day, call again with days=7.)")
    return "\n".join(lines)


@tool
def get_weather_forecast(city: str, days: int = 7) -> str:
    """Get the daily weather forecast for a city: conditions, temperature range,
    chance of rain and rain amount. days: 1-7 (day 1 is today).
    """
    days = max(1, min(days, 7))
    try:
        return fetch_forecast(city, days)
    except httpx.HTTPError as e:
        return f"Error: weather service failed: {e}"
