"""Historical and recent regional weather ingestion via Open-Meteo Archive API."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import INDIA_GRID_HUBS, WEATHER_RAW_PATH

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "rain",
    "apparent_temperature",
    "cloud_cover",
]


def _fetch_hub_weather(
    name: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download hourly weather for a single Indian grid hub from Open-Meteo."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=45)
    resp.raise_for_status()
    payload = resp.json()["hourly"]
    df = pd.DataFrame(payload)
    df["timestamp"] = pd.to_datetime(df["time"])
    df = df.drop(columns=["time"]).set_index("timestamp")
    df = df.add_prefix(f"{name}_")
    return df


def fetch_india_weather_hourly(
    start_date: str = "2023-01-01",
    end_date: str = "2025-10-01",
    cache_path: Path = WEATHER_RAW_PATH,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch and aggregate regional weather across India's 4 major power grid hubs.

    Computes national demand-weighted temperature, humidity, rainfall, apparent
    heat index, Cooling Degree Hours (CDH > 24C), and 30-day same-hour anomalies.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force_refresh:
        cached = pd.read_parquet(cache_path)
        if len(cached) > 0:
            logger.info("Using cached weather parquet at %s", cache_path)
            return cached

    hub_frames = []
    for hub_name, meta in INDIA_GRID_HUBS.items():
        logger.info("Fetching Open-Meteo weather for %s (%s)", hub_name, meta["region"])
        hub_df = _fetch_hub_weather(
            name=hub_name,
            lat=meta["lat"],
            lon=meta["lon"],
            start_date=start_date,
            end_date=end_date,
        )
        hub_frames.append(hub_df)

    merged = pd.concat(hub_frames, axis=1).sort_index()
    # Clean potential duplicate DST/API timestamps & interpolate rare missing hours
    merged = merged[~merged.index.duplicated(keep="last")]
    full_idx = pd.date_range(f"{start_date} 00:00:00", f"{end_date} 23:00:00", freq="1h")
    merged = merged.reindex(full_idx).interpolate(method="time").ffill().bfill()

    # Demand-weighted national grid weather signals
    for var in WEATHER_VARS:
        weighted = sum(
            merged[f"{hub}_{var}"] * meta["weight"]
            for hub, meta in INDIA_GRID_HUBS.items()
        )
        merged[f"nat_{var}"] = weighted

    # Heat indicators & cooling demand proxies
    merged["nat_cdh_24c"] = np.maximum(merged["nat_temperature_2m"] - 24.0, 0.0)
    merged["nat_heat_stress"] = (
        merged["nat_apparent_temperature"] - merged["nat_temperature_2m"]
    )
    merged["north_temp_c"] = merged["north_delhi_temperature_2m"]
    merged["west_temp_c"] = merged["west_mumbai_temperature_2m"]
    merged["south_temp_c"] = merged["south_chennai_temperature_2m"]

    # Causal 30-day same-hour climatology anomaly (uses strictly past 30 days at same hour)
    merged["hour_tmp"] = merged.index.hour
    rolling_norm_temp = (
        merged.groupby("hour_tmp")["nat_temperature_2m"]
        .transform(lambda s: s.shift(24).rolling(30, min_periods=7).mean())
    )
    rolling_norm_rain = (
        merged.groupby("hour_tmp")["nat_rain"]
        .transform(lambda s: s.shift(24).rolling(30, min_periods=7).mean())
    )
    merged["nat_temp_anomaly_30d"] = (merged["nat_temperature_2m"] - rolling_norm_temp).fillna(0.0)
    merged["nat_rain_anomaly_30d"] = (merged["nat_rain"] - rolling_norm_rain).fillna(0.0)
    merged = merged.drop(columns=["hour_tmp"])

    keep_cols = [
        "nat_temperature_2m",
        "nat_relative_humidity_2m",
        "nat_rain",
        "nat_apparent_temperature",
        "nat_cloud_cover",
        "nat_cdh_24c",
        "nat_heat_stress",
        "nat_temp_anomaly_30d",
        "nat_rain_anomaly_30d",
        "north_temp_c",
        "west_temp_c",
        "south_temp_c",
    ]
    out = merged[keep_cols].copy()
    out.index.name = "timestamp"
    out = out.reset_index()
    out.to_parquet(cache_path, index=False)
    return out
