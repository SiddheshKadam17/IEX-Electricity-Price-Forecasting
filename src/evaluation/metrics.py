"""Forecast evaluation metrics including MAE, RMSE, MAPE, and Directional Accuracy."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_baseline: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute core point and directional forecasting metrics.

    Directional accuracy measures:
    1. `directional_acc_step`: sign agreement of hour-to-hour changes (y_t - y_{t-1}).
    2. `directional_acc_vs_24h`: sign agreement of predicted vs actual change relative to
       the 24h-lagged reference price (vital for Day-Ahead rise/fall trader signals).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))

    # Safe MAPE (floor denominator at Rs. 0.50/kWh to prevent near-zero explosion)
    denom = np.maximum(np.abs(yt), 0.50)
    mape = float(np.mean(np.abs(err) / denom) * 100.0)
    smape = float(np.mean(2.0 * np.abs(err) / np.maximum(np.abs(yt) + np.abs(yp), 1e-6)) * 100.0)

    if len(yt) > 1:
        true_step = np.sign(np.diff(yt))
        pred_step = np.sign(np.diff(yp))
        dir_step = float(np.mean(true_step == pred_step) * 100.0)
    else:
        dir_step = float("nan")

    result = {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "smape_pct": smape,
        "directional_acc_step_pct": dir_step,
    }

    if y_baseline is not None and len(y_baseline) == len(yt):
        yb = np.asarray(y_baseline, dtype=float)
        dir_vs_base = float(np.mean(np.sign(yt - yb) == np.sign(yp - yb)) * 100.0)
        result["directional_acc_vs_24h_pct"] = dir_vs_base

    return result


def evaluate_by_conditions(eval_df: pd.DataFrame, pred_col: str) -> dict[str, pd.DataFrame]:
    """Break down model error across volatility regimes, hours, day types, and seasons.

    Expects `eval_df` to contain: `timestamp`, `y_true`, `y_baseline_24h`, `hour`,
    `is_non_working_day`, `season`, and `pred_col`.
    """
    df = eval_df.copy()
    df["abs_err"] = (df[pred_col] - df["y_true"]).abs()
    df["sq_err"] = (df[pred_col] - df["y_true"]) ** 2

    # High-volatility regime: top 20% absolute 24h price moves or spike >= Rs. 8/kWh
    df["abs_24h_move"] = (df["y_true"] - df["y_baseline_24h"]).abs()
    vol_thresh = df["abs_24h_move"].quantile(0.80)
    df["volatility_regime"] = np.where(
        (df["abs_24h_move"] >= vol_thresh) | (df["y_true"] >= 8.0),
        "High_Volatility_Spike",
        "Normal_Regime",
    )
    df["day_type"] = np.where(df["is_non_working_day"] == 1, "Weekend_or_Holiday", "Weekday")

    def _agg(group_col: str) -> pd.DataFrame:
        rows = []
        for key, grp in df.groupby(group_col):
            m = compute_metrics(
                grp["y_true"].values,
                grp[pred_col].values,
                grp["y_baseline_24h"].values,
            )
            m[group_col] = key
            m["n_hours"] = len(grp)
            rows.append(m)
        return pd.DataFrame(rows)

    return {
        "by_volatility": _agg("volatility_regime"),
        "by_hour": _agg("hour"),
        "by_day_type": _agg("day_type"),
        "by_season": _agg("season"),
    }
