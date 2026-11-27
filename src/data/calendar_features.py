"""Calendar, Indian holiday, and power-market seasonality feature builder."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def _indian_power_season(month: int) -> str:
    """Map calendar month to Indian power-grid seasonal demand regime."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer_PreMonsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "PostMonsoon"


def _tod_regime(hour: int) -> str:
    """Map hour of day (IST) to Indian grid Time-of-Day demand regime."""
    if 0 <= hour <= 5:
        return "OffPeak_Night"
    if 6 <= hour <= 10:
        return "Morning_Ramp"
    if 11 <= hour <= 16:
        return "Solar_Midday"
    if 17 <= hour <= 22:
        return "Evening_Peak"
    return "Late_Shoulder"


def build_calendar_features(timestamps: pd.Series) -> pd.DataFrame:
    """Generate calendar, cyclical time, Indian holiday, and seasonal indicators."""
    ts = pd.to_datetime(timestamps)
    years = sorted(ts.dt.year.unique().tolist())
    in_holidays = holidays.country_holidays("IN", years=years)

    df = pd.DataFrame({"timestamp": ts})
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["day_of_year"] = ts.dt.dayofyear
    df["month"] = ts.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = ts.dt.date.map(lambda d: int(d in in_holidays))
    df["is_non_working_day"] = ((df["is_weekend"] == 1) | (df["is_holiday"] == 1)).astype(int)

    # Cyclical encodings for linear/tree/neural consumption
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    df["season"] = df["month"].map(_indian_power_season)
    df["tod_regime"] = df["hour"].map(_tod_regime)
    df["is_evening_peak"] = df["hour"].between(18, 22).astype(int)
    df["is_solar_midday"] = df["hour"].between(11, 15).astype(int)

    # One-hot season flags for numeric models
    for s_name in ["Winter", "Summer_PreMonsoon", "Monsoon", "PostMonsoon"]:
        df[f"season_{s_name}"] = (df["season"] == s_name).astype(int)

    return df
