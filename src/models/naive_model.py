"""Seasonal 24-hour naive baseline forecaster for benchmark sanity checking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster


class SeasonalNaiveForecaster(BaseForecaster):
    """Predicts each hour t+h using the observed MCP 24 hours earlier (same hour yesterday)."""

    name = "SeasonalNaive_24h"

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "SeasonalNaiveForecaster":
        return self

    def predict_origins(
        self,
        full_df: pd.DataFrame,
        origin_timestamps: list[pd.Timestamp],
        horizon: int = 24,
    ) -> pd.DataFrame:
        ts_to_pos = {ts: idx for idx, ts in enumerate(full_df["timestamp"])}
        records = []
        for origin_ts in origin_timestamps:
            if origin_ts not in ts_to_pos:
                continue
            pos = ts_to_pos[origin_ts]
            window = full_df.iloc[pos + 1 : pos + 1 + horizon]
            if len(window) < horizon:
                continue
            y_pred = window["mcp_lag_24h"].values
            vol_band = np.maximum(window["same_hour_mcp_std_7d"].values, 0.35)
            records.append(
                pd.DataFrame(
                    {
                        "origin_ts": origin_ts,
                        "timestamp": window["timestamp"].values,
                        "horizon_h": np.arange(1, horizon + 1),
                        "y_true": window["mcp_mean"].values,
                        "y_baseline_24h": window["mcp_lag_24h"].values,
                        "y_pred": y_pred,
                        "q10": np.clip(y_pred - 1.28 * vol_band, 0.0, 20.0),
                        "q90": np.clip(y_pred + 1.28 * vol_band, 0.0, 20.0),
                    }
                )
            )
        return pd.concat(records, ignore_index=True) if records else pd.DataFrame()
