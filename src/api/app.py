"""FastAPI service exposing IEX forecasts, model benchmarks, and Trader Agent signals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.agent.trader_agent import IEXTraderAgent
from src.config import FEATURE_DATASET_PATH, MODELS_DIR, REPORTS_DIR
from src.models.lightgbm_model import LightGBMForecaster

app = FastAPI(
    title="IEX Electricity Price Forecasting & Trader Agent API",
    version="1.0.0",
    description="Day-Ahead Market (DAM) price forecasts (LightGBM, TimesFM, Kronos) and decision-support signals.",
)


class ForecastPoint(BaseModel):
    timestamp: str
    horizon_h: int
    y_true: float | None = None
    lightgbm_pred: float | None = None
    timesfm_pred: float | None = None
    kronos_pred: float | None = None
    ensemble_pred: float
    q10: float
    q90: float


class SignalResponse(BaseModel):
    signal: dict[str, Any]
    hourly_forecast: list[ForecastPoint]


def _load_test_predictions() -> pd.DataFrame:
    pred_path = REPORTS_DIR / "test_predictions_all_models.parquet"
    if not pred_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Evaluation predictions not found. Run `python -m src.run_pipeline` first.",
        )
    df = pd.read_parquet(pred_path)
    df["origin_ts"] = pd.to_datetime(df["origin_ts"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "IEX Electricity Price Forecasting & Trader Agent API",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "benchmark": "/models/benchmark",
            "trader_signal": "/trader-signal",
        },
        "note": "For visual charts and the Trader Desk UI, run `python -m streamlit run dashboard/app.py`.",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "master_features_ready": FEATURE_DATASET_PATH.exists(),
        "lgbm_model_ready": (MODELS_DIR / "lightgbm_iex.joblib").exists(),
        "benchmark_ready": (REPORTS_DIR / "benchmark_summary.json").exists(),
    }


@app.get("/models/benchmark")
def get_benchmark() -> dict[str, Any]:
    bench_path = REPORTS_DIR / "benchmark_summary.json"
    if not bench_path.exists():
        raise HTTPException(status_code=503, detail="Benchmark report not generated yet.")
    return json.loads(bench_path.read_text(encoding="utf-8"))


@app.get("/trader-signal", response_model=SignalResponse)
def get_trader_signal(
    origin_date: str | None = Query(
        default=None,
        description="Origin timestamp or YYYY-MM-DD date from the test window (defaults to latest available).",
    ),
) -> SignalResponse:
    preds_df = _load_test_predictions()
    features_df = pd.read_parquet(FEATURE_DATASET_PATH)
    features_df["timestamp"] = pd.to_datetime(features_df["timestamp"])

    origins = sorted(preds_df["origin_ts"].unique())
    if not origins:
        raise HTTPException(status_code=404, detail="No forecast origins available.")

    if origin_date:
        try:
            target = pd.Timestamp(origin_date)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid origin_date '{origin_date}'. Use YYYY-MM-DD (e.g., 2025-09-29).",
            ) from exc
        matches = [o for o in origins if o.date() == target.date() or o == target]
        chosen_origin = matches[0] if matches else min(origins, key=lambda o: abs(o - target))
    else:
        chosen_origin = origins[-1]

    win = preds_df[preds_df["origin_ts"] == chosen_origin].sort_values("horizon_h")
    ctx_rows = features_df[features_df["timestamp"] == chosen_origin]
    if ctx_rows.empty:
        raise HTTPException(status_code=404, detail=f"Context row missing for {chosen_origin}")
    ctx_row = ctx_rows.iloc[0]

    model_dict = {}
    for col, name in [
        ("lightgbm_pred", "LightGBM"),
        ("timesfm_pred", "TimesFM"),
        ("kronos_pred", "Kronos"),
    ]:
        if col in win.columns and win[col].notna().all():
            model_dict[name] = pd.DataFrame(
                {
                    "y_pred": win[col].values,
                    "q10": win["q10"].values,
                    "q90": win["q90"].values,
                }
            )

    agent = IEXTraderAgent()
    signal = agent.evaluate_window(chosen_origin, model_dict, ctx_row)

    hourly = [
        ForecastPoint(
            timestamp=pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M"),
            horizon_h=int(r["horizon_h"]),
            y_true=round(float(r["y_true"]), 3) if pd.notna(r["y_true"]) else None,
            lightgbm_pred=round(float(r["lightgbm_pred"]), 3) if pd.notna(r.get("lightgbm_pred")) else None,
            timesfm_pred=round(float(r["timesfm_pred"]), 3) if pd.notna(r.get("timesfm_pred")) else None,
            kronos_pred=round(float(r["kronos_pred"]), 3) if pd.notna(r.get("kronos_pred")) else None,
            ensemble_pred=round(float(r["ensemble_pred"]), 3),
            q10=round(float(r["q10"]), 3),
            q90=round(float(r["q90"]), 3),
        )
        for _, r in win.iterrows()
    ]
    return SignalResponse(signal=signal.to_dict(), hourly_forecast=hourly)
