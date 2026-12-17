"""Tool tests. No network: HTTP and search are faked."""

import httpx
import pytest

from lucy.tools import calculator, get_current_datetime, get_weather_forecast, web_search
from lucy.tools import search as search_mod
from lucy.tools import weather as weather_mod

# ---- calculator ----


@pytest.mark.parametrize(
    ("expr", "expected"),
    [("2 + 3 * 4", "14"), ("(120 * 0.15) + 8", "26.0"), ("2^10", "1024"), ("sqrt(16)", "4.0")],
)
def test_calculator(expr, expected):
    assert calculator.invoke({"expression": expr}) == expected


@pytest.mark.parametrize(
    "expr", ['__import__("os").system("dir")', "open('x')", "1/0", "9**99999", "a + 1"]
)
def test_calculator_rejects_unsafe_or_bad(expr):
    assert calculator.invoke({"expression": expr}).startswith("Error")


# ---- clock ----


def test_clock_default_timezone():
    assert "Asia/Kuala_Lumpur" in get_current_datetime.invoke({})


def test_clock_bad_timezone():
    assert get_current_datetime.invoke({"timezone": "Mars/Base"}).startswith("Error")


# ---- weather ----


def fake_weather_client(geo_results):
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding" in request.url.host:
            return httpx.Response(200, json={"results": geo_results} if geo_results else {})
        return httpx.Response(
            200,
            json={
                "daily": {
                    "time": ["2026-12-16", "2026-12-17"],
                    "weather_code": [0, 63],
                    "temperature_2m_min": [24.2, 23.8],
                    "temperature_2m_max": [33.1, 30.4],
                    "precipitation_probability_max": [10, 90],
                    "precipitation_sum": [0.0, 12.5],
                }
            },
        )

    return lambda: httpx.Client(transport=httpx.MockTransport(handler))


def test_weather_formats_forecast(monkeypatch):
    place = [{"name": "Kuala Lumpur", "country": "Malaysia", "latitude": 3.1, "longitude": 101.7}]
    monkeypatch.setattr(weather_mod, "_client", fake_weather_client(place))
    out = get_weather_forecast.invoke({"city": "Kuala Lumpur", "days": 2})
    assert "Kuala Lumpur, Malaysia" in out
    assert "2026-12-17: rain" in out and "rain chance 90%" in out


def test_weather_expands_abbreviation(monkeypatch):
    asked = []
    place = [{"name": "Kuala Lumpur", "country": "Malaysia", "latitude": 3.1, "longitude": 101.7}]
    fake = fake_weather_client(place)

    def spy():
        client = fake()
        original = client.get

        def get(url, params=None):
            if "name" in (params or {}):
                asked.append(params["name"])
            return original(url, params=params)

        client.get = get
        return client

    monkeypatch.setattr(weather_mod, "_client", spy)
    get_weather_forecast.invoke({"city": "KL"})
    assert asked == ["Kuala Lumpur"]


def test_weather_unknown_city(monkeypatch):
    monkeypatch.setattr(weather_mod, "_client", fake_weather_client(None))
    assert get_weather_forecast.invoke({"city": "Atlantis"}).startswith("Error")


def test_weather_http_failure(monkeypatch):
    def broken():
        return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))

    monkeypatch.setattr(weather_mod, "_client", broken)
    assert "weather service failed" in get_weather_forecast.invoke({"city": "KL"})


# ---- search ----


def test_search_formats_results(monkeypatch):
    fake = [{"title": "LangChain", "href": "https://langchain.com", "body": "LLM framework"}]
    monkeypatch.setattr(search_mod, "_search", lambda q, n: fake)
    out = web_search.invoke({"query": "langchain"})
    assert "1. LangChain" in out and "https://langchain.com" in out


def test_search_failure_is_reported(monkeypatch):
    def boom(q, n):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(search_mod, "_search", boom)
    assert web_search.invoke({"query": "x"}).startswith("Error")
