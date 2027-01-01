"""Weather via Open-Meteo (no API key). Read-only, https, fixed host, cached."""

from __future__ import annotations

import json
from typing import Callable
from urllib.parse import urlencode

from .common import ConnectorError, TTLCache, guarded_get, mark_untrusted

HOST = "api.open-meteo.com"

# WMO weather interpretation codes used by Open-Meteo.
_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
    51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 56: "freezing drizzle", 57: "heavy freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light rain showers",
    81: "rain showers", 82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


def describe_code(code) -> str:
    try:
        return _CODES.get(int(code), f"weather code {int(code)}")
    except (TypeError, ValueError):
        return "unknown conditions"


class WeatherConnector:
    def __init__(
        self,
        latitude: float,
        longitude: float,
        location_name: str = "",
        units: str = "metric",
        cache_ttl_s: float = 900.0,
        fetcher=None,
        clock: Callable[[], float] | None = None,
    ):
        try:
            self.latitude, self.longitude = float(latitude), float(longitude)
        except (TypeError, ValueError):
            raise ConnectorError("weather latitude/longitude must be numbers") from None
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180):
            raise ConnectorError("weather latitude/longitude out of range")
        if units not in ("metric", "imperial"):
            raise ConnectorError("weather units must be metric or imperial")
        self.location_name = str(location_name or "")
        self.units = units
        self.fetcher = fetcher
        self.cache = TTLCache(cache_ttl_s, clock)

    @classmethod
    def from_config(cls, cfg: dict, **kw) -> "WeatherConnector":
        return cls(
            latitude=cfg.get("latitude"), longitude=cfg.get("longitude"),
            location_name=cfg.get("location_name", ""), units=cfg.get("units", "metric"),
            cache_ttl_s=cfg.get("cache_ttl_s", 900), **kw,
        )

    def url(self) -> str:
        query = {
            "latitude": f"{self.latitude:g}", "longitude": f"{self.longitude:g}",
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto", "forecast_days": "1",
        }
        if self.units == "imperial":
            query.update({"temperature_unit": "fahrenheit", "wind_speed_unit": "mph"})
        return f"https://{HOST}/v1/forecast?{urlencode(query, safe=',')}"

    def report(self) -> str:
        key = self.url()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        body = guarded_get(key, self.fetcher, allowed_domains=[HOST], max_bytes=200_000)
        try:
            data = json.loads(body.decode("utf-8", errors="replace"))
            cur = data["current"]
            temp, feels = float(cur["temperature_2m"]), float(cur["apparent_temperature"])
            humidity, wind = float(cur["relative_humidity_2m"]), float(cur["wind_speed_10m"])
            cond = describe_code(cur.get("weather_code"))
        except (ValueError, KeyError, TypeError):
            raise ConnectorError("weather reply could not be parsed (unexpected JSON)") from None
        deg = "F" if self.units == "imperial" else "C"
        speed = "mph" if self.units == "imperial" else "km/h"
        where = self.location_name or f"{self.latitude:g}, {self.longitude:g}"
        lines = [f"Weather for {where}: {cond}, {temp:.0f} {deg} (feels {feels:.0f}), humidity {humidity:.0f}%, wind {wind:.0f} {speed}."]
        daily = data.get("daily") or {}
        try:
            lines.append(
                f"Today: high {float(daily['temperature_2m_max'][0]):.0f} {deg}, low {float(daily['temperature_2m_min'][0]):.0f} {deg}, "
                f"chance of rain {float(daily['precipitation_probability_max'][0]):.0f}%."
            )
        except (KeyError, IndexError, TypeError, ValueError):
            pass  # no forecast block; report the current weather only
        out = mark_untrusted("weather (Open-Meteo)", "\n".join(lines))
        self.cache.put(key, out)
        return out
