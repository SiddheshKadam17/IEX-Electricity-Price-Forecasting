"""Leak-free feature engineering for 24-hour-ahead IEX DAM forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_DATASET_PATH

# Features strictly computable from target-time deterministic/weather + >=24h lagged market history
BASE_FEATURE_COLUMNS = [
    # Same-hour lagged MCP profiles (always <= t0 for any 1..24h forecast)
    "mcp_lag_24h",
    "mcp_lag_48h",
    "mcp_lag_72h",
    "mcp_lag_168h",
    "mcp_dod_diff_24h",
    "mcp_wow_diff_168h",
    "same_hour_mcp_mean_7d",
    "same_hour_mcp_std_7d",
    "same_hour_mcp_mean_30d",
    # Rolling 24h+ market regime stats (shifted by 24h so valid across entire next-day horizon)
    "mcp_roll_mean_24h",
    "mcp_roll_std_24h",
    "mcp_roll_min_24h",
    "mcp_roll_max_24h",
    "mcp_roll_mean_72h",
    "mcp_roll_mean_168h",
    "mcp_roll_std_168h",
    "mcp_intra_std_lag24h",
    # Market fundamentals & cross-market spreads (lagged >= 24h)
    "demand_gw_lag24h",
    "supply_gw_lag24h",
    "volume_lag24h",
    "reserve_margin_gw_lag24h",
    "demand_supply_ratio_lag24h",
    "mcv_clearing_ratio_lag24h",
    "rtm_mcp_lag24h",
    "gdam_mcp_lag24h",
    "dam_minus_rtm_lag24h",
    "dam_minus_gdam_lag24h",
    # Weather & anomalies (target-hour NWP + 24h change)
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
    "nat_temp_diff_24h",
    # News signals (lagged >= 24h)
    "news_sentiment_lag24h",
    "news_price_pressure_lag24h",
    "news_event_count_72h_lag24h",
    "news_topic_intensity_lag24h",
    "news_relevant_freq_7d_lag24h",
    # Calendar & seasonality
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "is_non_working_day",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_evening_peak",
    "is_solar_midday",
    "season_Winter",
    "season_Summer_PreMonsoon",
    "season_Monsoon",
    "season_PostMonsoon",
]


def engineer_features(master_df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Create leak-free tabular features from the aligned hourly master dataset.

    Every market, fundamental, and news lag uses at least a 24-hour shift relative to
    the target hour, guaranteeing zero target leakage across the full 24h DAM horizon.
    """
    df = master_df.sort_values("timestamp").reset_index(drop=True).copy()

    # 1. Price history lags & differences
    for lag in (24, 48, 72, 168):
        df[f"mcp_lag_{lag}h"] = df["mcp_mean"].shift(lag)

    df["mcp_dod_diff_24h"] = df["mcp_lag_24h"] - df["mcp_lag_48h"]
    df["mcp_wow_diff_168h"] = df["mcp_lag_24h"] - df["mcp_lag_168h"]

    # Same-hour trailing profiles (shifted by 24h first so current day never leaks)
    df["same_hour_mcp_mean_7d"] = (
        df.groupby("hour")["mcp_mean"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
    )
    df["same_hour_mcp_std_7d"] = (
        df.groupby("hour")["mcp_mean"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=2).std())
        .fillna(0.0)
    )
    df["same_hour_mcp_mean_30d"] = (
        df.groupby("hour")["mcp_mean"]
        .transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean())
    )

    # Rolling distribution features anchored >= 24h back
    shifted_mcp = df["mcp_mean"].shift(24)
    df["mcp_roll_mean_24h"] = shifted_mcp.rolling(24, min_periods=6).mean()
    df["mcp_roll_std_24h"] = shifted_mcp.rolling(24, min_periods=6).std().fillna(0.0)
    df["mcp_roll_min_24h"] = shifted_mcp.rolling(24, min_periods=6).min()
    df["mcp_roll_max_24h"] = shifted_mcp.rolling(24, min_periods=6).max()
    df["mcp_roll_mean_72h"] = shifted_mcp.rolling(72, min_periods=12).mean()
    df["mcp_roll_mean_168h"] = shifted_mcp.rolling(168, min_periods=24).mean()
    df["mcp_roll_std_168h"] = shifted_mcp.rolling(168, min_periods=24).std().fillna(0.0)
    df["mcp_intra_std_lag24h"] = df["mcp_intra_std"].shift(24)

    # 2. Fundamental demand, supply, and cross-market signals (>= 24h lag)
    df["demand_gw_lag24h"] = df["demand_gw"].shift(24)
    df["supply_gw_lag24h"] = df["supply_gw"].shift(24)
    df["volume_lag24h"] = df["volume"].shift(24)
    df["reserve_margin_gw_lag24h"] = df["supply_gw_lag24h"] - df["demand_gw_lag24h"]
    df["demand_supply_ratio_lag24h"] = df["demand_gw_lag24h"] / np.maximum(
        df["supply_gw_lag24h"], 0.1
    )
    df["mcv_clearing_ratio_lag24h"] = (df["volume_lag24h"] / 4.0) / np.maximum(
        df["demand_gw_lag24h"], 0.1
    )
    df["rtm_mcp_lag24h"] = df["rtm_mcp_mean"].shift(24)
    df["gdam_mcp_lag24h"] = df["gdam_mcp_mean"].shift(24)
    df["dam_minus_rtm_lag24h"] = df["mcp_lag_24h"] - df["rtm_mcp_lag24h"]
    df["dam_minus_gdam_lag24h"] = df["mcp_lag_24h"] - df["gdam_mcp_lag24h"]

    # 3. Weather dynamics
    df["nat_temp_diff_24h"] = df["nat_temperature_2m"] - df["nat_temperature_2m"].shift(24)

    # 4. News signals (>= 24h lag)
    df["news_sentiment_lag24h"] = df["news_sentiment"].shift(24)
    df["news_price_pressure_lag24h"] = df["news_price_pressure"].shift(24)
    df["news_event_count_72h_lag24h"] = df["news_event_count_72h"].shift(24)
    df["news_topic_intensity_lag24h"] = df["news_topic_intensity"].shift(24)
    df["news_relevant_freq_7d_lag24h"] = df["news_relevant_freq_7d"].shift(24)

    # Drop initial warmup rows where 168h+24h lags or any engineered feature are NaN
    df = df.dropna(subset=BASE_FEATURE_COLUMNS).reset_index(drop=True)

    if save:
        FEATURE_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(FEATURE_DATASET_PATH, index=False)

    return df
