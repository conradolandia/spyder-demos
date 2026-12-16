#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download and cache datasets used by the Spyder plot demos.

Sources:
- Open-Meteo Historical Weather API (ERA5 / IFS reanalysis)
- Palmer penguins CSV from the seaborn-data repository
- Jacksboro fault DEM already stored in this folder
- Yahoo Finance daily prices via yfinance
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data" / "plots"
DEM_PATH = ROOT / "jacksboro_fault_dem.npz"

CHICAGO_LAT = 41.98
CHICAGO_LON = -87.90
SNAPSHOT_DATE = "2025-01-15"
SNAPSHOT_HOUR = 12
USER_AGENT = "SpyderDemos/1.0"


def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def _download_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    delay = 2.0
    last_error = None
    for _ in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code != 429:
                raise
            time.sleep(delay)
            delay *= 2
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(delay)
            delay *= 2
    raise last_error


def _load_or_download_json(name: str, url: str):
    path = _cache_path(name)
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    try:
        payload = json.loads(_download_bytes(url).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not download {name} and no cache exists at {path}"
        ) from exc

    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(
            f"Open-Meteo error for {name}: {payload.get('reason')}"
        )

    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return payload


def _load_or_download_text(name: str, url: str) -> str:
    path = _cache_path(name)
    if path.exists():
        return path.read_text(encoding="utf-8")

    try:
        text = _download_bytes(url).decode("utf-8")
    except (urllib.error.URLError, TimeoutError, UnicodeDecodeError) as exc:
        raise RuntimeError(
            f"Could not download {name} and no cache exists at {path}"
        ) from exc

    path.write_text(text, encoding="utf-8")
    return text


def _archive_url(params: dict) -> str:
    return (
        "https://archive-api.open-meteo.com/v1/archive?"
        + urllib.parse.urlencode(params)
    )


def load_chicago_daily_2025() -> pd.DataFrame:
    """Daily Chicago / O'Hare weather for 2025."""
    payload = _load_or_download_json(
        "chicago_daily_2025.json",
        _archive_url({
            "latitude": CHICAGO_LAT,
            "longitude": CHICAGO_LON,
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
            "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
            "timezone": "America/Chicago",
            "wind_speed_unit": "ms",
        }),
    )
    daily = payload["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "temp_max_c": daily["temperature_2m_max"],
        "temp_min_c": daily["temperature_2m_min"],
        "wind_max_ms": daily["wind_speed_10m_max"],
    })


def load_chicago_hourly_2025() -> pd.DataFrame:
    """Hourly Chicago / O'Hare weather for 2025."""
    payload = _load_or_download_json(
        "chicago_hourly_2025.json",
        _archive_url({
            "latitude": CHICAGO_LAT,
            "longitude": CHICAGO_LON,
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
            "hourly": (
                "temperature_2m,relative_humidity_2m,surface_pressure,"
                "wind_speed_10m,wind_direction_10m"
            ),
            "timezone": "America/Chicago",
            "wind_speed_unit": "ms",
        }),
    )
    hourly = payload["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(hourly["time"]),
        "temp_c": hourly["temperature_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "pressure_hpa": hourly["surface_pressure"],
        "wind_ms": hourly["wind_speed_10m"],
        "wind_dir_deg": hourly["wind_direction_10m"],
    })


def load_chicago_hourly_week() -> pd.DataFrame:
    """Hourly Chicago weather for one week in January 2025."""
    payload = _load_or_download_json(
        "chicago_hourly_week_2025-01-13.json",
        _archive_url({
            "latitude": CHICAGO_LAT,
            "longitude": CHICAGO_LON,
            "start_date": "2025-01-13",
            "end_date": "2025-01-19",
            "hourly": "temperature_2m,relative_humidity_2m,surface_pressure",
            "timezone": "America/Chicago",
        }),
    )
    hourly = payload["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(hourly["time"]),
        "temp_c": hourly["temperature_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "pressure_hpa": hourly["surface_pressure"],
    })


def great_lakes_grid_axes():
    """Regular longitude / latitude axes covering the Great Lakes."""
    lats = np.linspace(42.0, 48.5, 10)
    lons = np.linspace(-91.5, -76.5, 12)
    return lons, lats


def load_great_lakes_snapshot() -> dict:
    """
    Great Lakes temperature and wind on 15 Jan 2025.

    Returns arrays shaped (n_lat, n_lon).
    """
    lons, lats = great_lakes_grid_axes()
    lat_list = []
    lon_list = []
    for lat in lats:
        for lon in lons:
            lat_list.append(f"{lat:.2f}")
            lon_list.append(f"{lon:.2f}")

    payload = _load_or_download_json(
        "great_lakes_2025-01-15.json",
        _archive_url({
            "latitude": ",".join(lat_list),
            "longitude": ",".join(lon_list),
            "start_date": SNAPSHOT_DATE,
            "end_date": SNAPSHOT_DATE,
            "hourly": (
                "temperature_2m,wind_speed_10m,wind_direction_10m,"
                "wind_speed_100m,wind_direction_100m"
            ),
            "timezone": "GMT",
            "wind_speed_unit": "ms",
        }),
    )
    if not isinstance(payload, list):
        raise RuntimeError("Expected a list of Great Lakes locations")

    n_lat = len(lats)
    n_lon = len(lons)
    hour = SNAPSHOT_HOUR

    def field(name: str) -> np.ndarray:
        values = [location["hourly"][name][hour] for location in payload]
        return np.asarray(values, dtype=float).reshape(n_lat, n_lon)

    temp = field("temperature_2m")
    speed_10 = field("wind_speed_10m")
    dir_10 = field("wind_direction_10m")
    speed_100 = field("wind_speed_100m")
    dir_100 = field("wind_direction_100m")

    def components(speed: np.ndarray, direction_deg: np.ndarray):
        direction = np.deg2rad(direction_deg)
        # Meteorological direction is where the wind comes from.
        u = -speed * np.sin(direction)
        v = -speed * np.cos(direction)
        return u, v

    u10, v10 = components(speed_10, dir_10)
    u100, v100 = components(speed_100, dir_100)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    return {
        "lon": lon_grid,
        "lat": lat_grid,
        "temp_c": temp,
        "speed_10": speed_10,
        "u10": u10,
        "v10": v10,
        "speed_100": speed_100,
        "u100": u100,
        "v100": v100,
    }


def load_earth_temperature() -> dict:
    """Coarse global 2 m mean temperature on 15 Jan 2025."""
    lats = np.arange(-80.0, 80.1, 10.0)
    lons = np.arange(-180.0, 180.0, 10.0)
    pairs = [(lat, lon) for lat in lats for lon in lons]

    path = _cache_path("earth_temp_2025-01-15.json")
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            records = json.load(handle)
    else:
        records = []
        batch_size = 120
        try:
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                url = _archive_url({
                    "latitude": ",".join(f"{lat:.1f}" for lat, _ in batch),
                    "longitude": ",".join(f"{lon:.1f}" for _, lon in batch),
                    "start_date": SNAPSHOT_DATE,
                    "end_date": SNAPSHOT_DATE,
                    "daily": "temperature_2m_mean",
                    "timezone": "GMT",
                })
                payload = json.loads(_download_bytes(url).decode("utf-8"))
                if isinstance(payload, dict):
                    if payload.get("error"):
                        raise RuntimeError(payload.get("reason"))
                    payload = [payload]
                for location in payload:
                    records.append({
                        "latitude": location["latitude"],
                        "longitude": location["longitude"],
                        "temp_c": location["daily"]["temperature_2m_mean"][0],
                    })
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                RuntimeError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "Could not download earth_temp_2025-01-15.json and no cache "
                f"exists at {path}"
            ) from exc

        with path.open("w", encoding="utf-8") as handle:
            json.dump(records, handle)

    temp = np.asarray([row["temp_c"] for row in records], dtype=float)
    temp = temp.reshape(len(lats), len(lons))
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    return {"lon": lon_grid, "lat": lat_grid, "temp_c": temp}


def load_penguins() -> pd.DataFrame:
    """Palmer Archipelago penguin measurements."""
    text = _load_or_download_text(
        "penguins.csv",
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv",
    )
    from io import StringIO
    frame = pd.read_csv(StringIO(text))
    return frame.dropna(
        subset=["bill_length_mm", "bill_depth_mm", "body_mass_g", "species", "island"]
    )


def load_aapl_2025() -> pd.DataFrame:
    """AAPL daily close and volume for 2025."""
    path = _cache_path("aapl_2025.csv")
    if path.exists():
        frame = pd.read_csv(path, parse_dates=["date"])
        return frame

    try:
        import yfinance as yf
        raw = yf.download(
            "AAPL",
            start="2025-01-01",
            end="2026-01-01",
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not download AAPL prices and no cache exists at {path}"
        ) from exc

    if raw.empty:
        raise RuntimeError(
            f"AAPL download returned no rows and no cache exists at {path}"
        )

    close = raw["Close"]
    volume = raw["Volume"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
        volume = volume.iloc[:, 0]

    frame = pd.DataFrame({
        "date": close.index,
        "close": close.to_numpy(dtype=float),
        "volume": volume.to_numpy(dtype=float),
    })
    frame.to_csv(path, index=False)
    return frame


def load_jacksboro_dem(stride: int = 1) -> dict:
    """Jacksboro fault elevation grid. Coordinates are degrees, elevation metres."""
    if not DEM_PATH.exists():
        raise RuntimeError(f"Missing DEM file: {DEM_PATH}")

    with np.load(DEM_PATH) as dem:
        elevation = dem["elevation"].astype(float)
        nrows, ncols = elevation.shape
        lon = np.linspace(float(dem["xmin"]), float(dem["xmax"]), ncols)
        lat = np.linspace(float(dem["ymin"]), float(dem["ymax"]), nrows)

    elevation = elevation[::stride, ::stride]
    lon = lon[::stride]
    lat = lat[::stride]
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    return {
        "lon": lon_grid,
        "lat": lat_grid,
        "elevation_m": elevation,
        "xmin": float(lon.min()),
        "xmax": float(lon.max()),
        "ymin": float(min(lat.min(), lat.max())),
        "ymax": float(max(lat.min(), lat.max())),
    }
