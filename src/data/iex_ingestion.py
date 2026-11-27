"""IEX (Indian Energy Exchange) historical market data ingestion and cleaning."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import IEX_RAW_PATH, IEX_RAW_URL

logger = logging.getLogger(__name__)

NUMERIC_COLS = [
    "IEX_Demand (GW)",
    "IEX_Supply (GW)",
    "MCP (Rs./kWh)",
    "MCV (GW)",
]


def download_iex_raw(url: str = IEX_RAW_URL, dest: Path = IEX_RAW_PATH) -> Path:
    """Download the raw IEX historical CSV if not already present locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        logger.info("Using cached raw IEX CSV at %s", dest)
        return dest
    logger.info("Downloading raw IEX market data from %s", url)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def _clean_segment(df: pd.DataFrame, segment: str) -> pd.DataFrame:
    """Filter, deduplicate, coerce numerics, and sort one IEX market segment."""
    sub = df[df["TYPE"] == segment].copy()
    sub["timestamp"] = pd.to_datetime(
        sub["Date"].astype(str).str.strip() + " " + sub["Time_Block"].astype(str).str.strip(),
        errors="coerce",
    )
    sub = sub.dropna(subset=["timestamp"])
    for col in NUMERIC_COLS:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    sub = (
        sub.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .set_index("timestamp")
    )
    return sub


def load_and_clean_iex_hourly(raw_path: Path = IEX_RAW_PATH) -> pd.DataFrame:
    """Load raw 15-minute IEX data (DAM, GDAM, RTM), clean, and resample to 1-hour bars.

    Produces hourly OHLCV K-line columns for Kronos (`open`, `high`, `low`, `close`,
    `volume`, `amount`) alongside `mcp_mean`, `demand_gw`, `supply_gw`, `mcv_gw`,
    plus aligned GDAM and RTM cross-market prices.
    """
    if not raw_path.exists():
        download_iex_raw(dest=raw_path)

    raw = pd.read_csv(raw_path, low_memory=False)
    valid_cols = [c for c in raw.columns if not str(c).startswith("Unnamed")]
    raw = raw[valid_cols]

    dam = _clean_segment(raw, "DAM")
    gdam = _clean_segment(raw, "GDAM")
    rtm = _clean_segment(raw, "RTM")

    # Reindex DAM onto a complete 15-minute grid and repair any transient gaps
    full_15m = pd.date_range(dam.index.min(), dam.index.max(), freq="15min")
    dam = dam.reindex(full_15m)
    dam["dam_missing_flag"] = dam["MCP (Rs./kWh)"].isna().astype(int)
    for col in NUMERIC_COLS:
        dam[col] = dam[col].interpolate(method="time", limit=8).ffill().bfill()

    # Aggregate 15-minute DAM blocks to 1-hour OHLCV + market fundamentals
    hourly = dam.resample("1h").agg(
        open=("MCP (Rs./kWh)", "first"),
        high=("MCP (Rs./kWh)", "max"),
        low=("MCP (Rs./kWh)", "min"),
        close=("MCP (Rs./kWh)", "last"),
        mcp_mean=("MCP (Rs./kWh)", "mean"),
        mcp_intra_std=("MCP (Rs./kWh)", "std"),
        volume=("MCV (GW)", "sum"),
        demand_gw=("IEX_Demand (GW)", "mean"),
        supply_gw=("IEX_Supply (GW)", "mean"),
        dam_missing_blocks=("dam_missing_flag", "sum"),
    )
    hourly["mcp_intra_std"] = hourly["mcp_intra_std"].fillna(0.0)
    # Volume-weighted / notional turnover proxy for Kronos `amount`
    hourly["amount"] = hourly["mcp_mean"] * hourly["volume"]

    # Align GDAM & RTM hourly prices on the exact same hourly index (safe bounded ffill for missing RTM tail)
    gdam_hourly = gdam["MCP (Rs./kWh)"].resample("1h").mean().rename("gdam_mcp_mean")
    rtm_hourly = rtm["MCP (Rs./kWh)"].resample("1h").mean().rename("rtm_mcp_mean")

    hourly = hourly.join(gdam_hourly, how="left").join(rtm_hourly, how="left")
    hourly["rtm_available_flag"] = (~hourly["rtm_mcp_mean"].isna()).astype(int)
    hourly["gdam_mcp_mean"] = hourly["gdam_mcp_mean"].interpolate(limit=12).ffill().bfill()
    hourly["rtm_mcp_mean"] = hourly["rtm_mcp_mean"].ffill().bfill()

    # Sanity bounds for IEX price cap (Rs. 0 to 20/kWh historical CERC cap)
    for col in ["open", "high", "low", "close", "mcp_mean"]:
        hourly[col] = np.clip(hourly[col], 0.0, 20.0)

    hourly.index.name = "timestamp"
    return hourly.reset_index()
