"""Unit and integration tests for IEX forecasting and Trader Agent pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.agent.trader_agent import IEXTraderAgent, simulate_bess_arbitrage_backtest
from src.data.calendar_features import build_calendar_features
from src.evaluation.metrics import compute_metrics
from src.features.engineer import BASE_FEATURE_COLUMNS, engineer_features


def _make_synthetic_master(n_hours: int = 300) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n_hours, freq="1h")
    rng = np.random.default_rng(7)
    base = 4.0 + 1.5 * np.sin(2 * np.pi * ts.hour / 24.0) + rng.normal(0, 0.2, n_hours)
    cal = build_calendar_features(pd.Series(ts))
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": base - 0.1,
            "high": base + 0.2,
            "low": base - 0.2,
            "close": base + 0.05,
            "mcp_mean": base,
            "mcp_intra_std": np.full(n_hours, 0.15),
            "volume": rng.uniform(10, 20, n_hours),
            "demand_gw": rng.uniform(5, 8, n_hours),
            "supply_gw": rng.uniform(15, 22, n_hours),
            "dam_missing_blocks": np.zeros(n_hours),
            "amount": base * 15.0,
            "gdam_mcp_mean": base + 0.1,
            "rtm_mcp_mean": base - 0.1,
            "rtm_available_flag": np.ones(n_hours),
            "nat_temperature_2m": 28.0 + 4.0 * np.sin(2 * np.pi * ts.hour / 24.0),
            "nat_relative_humidity_2m": np.full(n_hours, 55.0),
            "nat_rain": np.zeros(n_hours),
            "nat_apparent_temperature": np.full(n_hours, 31.0),
            "nat_cloud_cover": np.full(n_hours, 20.0),
            "nat_cdh_24c": np.maximum(28.0 + 4.0 * np.sin(2 * np.pi * ts.hour / 24.0) - 24.0, 0.0),
            "nat_heat_stress": np.full(n_hours, 3.0),
            "nat_temp_anomaly_30d": np.full(n_hours, 1.8),
            "nat_rain_anomaly_30d": np.zeros(n_hours),
            "north_temp_c": np.full(n_hours, 32.0),
            "west_temp_c": np.full(n_hours, 30.0),
            "south_temp_c": np.full(n_hours, 29.0),
            "news_sentiment": np.full(n_hours, -0.1),
            "news_price_pressure": np.full(n_hours, 0.35),
            "news_event_count_72h": np.full(n_hours, 5.0),
            "news_topic_intensity": np.full(n_hours, 0.5),
            "news_relevant_freq_7d": np.full(n_hours, 1.2),
        }
    )
    return df.merge(cal, on="timestamp", how="left")


def test_feature_engineering_no_nulls_and_causal_lags() -> None:
    master = _make_synthetic_master(320)
    feats = engineer_features(master, save=False)
    assert len(feats) > 50
    for col in BASE_FEATURE_COLUMNS:
        assert col in feats.columns, f"Missing feature {col}"
        assert not feats[col].isna().any(), f"NaN in {col}"

    # Verify lag 24h equals mcp_mean from 24 rows earlier in master
    sample_ts = feats["timestamp"].iloc[10]
    lag24_val = feats.loc[feats["timestamp"] == sample_ts, "mcp_lag_24h"].iloc[0]
    expected = master.loc[master["timestamp"] == sample_ts - pd.Timedelta(hours=24), "mcp_mean"].iloc[0]
    assert np.isclose(lag24_val, expected)


def test_metrics_computation() -> None:
    y_true = np.array([3.0, 4.0, 5.0, 3.5])
    y_pred = np.array([3.1, 4.2, 4.8, 3.4])
    y_base = np.array([3.2, 3.5, 4.0, 4.0])
    m = compute_metrics(y_true, y_pred, y_base)
    assert m["mae"] > 0
    assert m["rmse"] >= m["mae"]
    assert m["directional_acc_step_pct"] == 100.0
    assert m["directional_acc_vs_24h_pct"] == 100.0


def test_trader_agent_bullish_and_caution_logic() -> None:
    agent = IEXTraderAgent()
    origin = pd.Timestamp("2025-05-15 23:00:00")
    ctx = pd.Series(
        {
            "mcp_roll_mean_24h": 4.0,
            "nat_temp_anomaly_30d": 2.5,
            "demand_supply_ratio_lag24h": 0.55,
            "reserve_margin_gw_lag24h": 5.0,
            "news_sentiment_lag24h": -0.2,
            "news_price_pressure_lag24h": 0.35,
        }
    )
    up_fc = pd.DataFrame(
        {
            "y_pred": np.linspace(4.2, 5.5, 24),
            "q10": np.linspace(3.9, 5.0, 24),
            "q90": np.linspace(4.5, 6.0, 24),
        }
    )
    sig = agent.evaluate_window(
        origin,
        {"LightGBM": up_fc, "TimesFM": up_fc, "Kronos": up_fc},
        ctx,
    )
    assert sig.signal == "PRICE_LIKELY_TO_RISE"
    assert sig.confidence_level in ("HIGH", "MEDIUM")
    assert sig.expected_change_pct > 10.0

    # High uncertainty triggers caution
    noisy_fc = pd.DataFrame(
        {
            "y_pred": np.full(24, 4.3),
            "q10": np.full(24, 1.5),
            "q90": np.full(24, 8.5),
        }
    )
    caution = agent.evaluate_window(origin, {"LightGBM": noisy_fc}, ctx)
    assert caution.signal == "HIGH_UNCERTAINTY_CAUTION"


def test_bess_arbitrage_backtest() -> None:
    rows = []
    for day in range(5):
        origin = pd.Timestamp("2025-06-01 23:00:00") + pd.Timedelta(days=day)
        for h in range(1, 25):
            price = 2.5 if h <= 6 else (7.5 if 18 <= h <= 22 else 4.0)
            rows.append(
                {
                    "origin_ts": origin,
                    "horizon_h": h,
                    "y_true": price,
                    "ensemble_pred": price + 0.1,
                }
            )
    res = simulate_bess_arbitrage_backtest(pd.DataFrame(rows))
    assert res["total_days"] == 5
    assert res["total_agent_pnl_rs"] > 0
    assert res["win_rate_pct"] == 100.0


def test_fastapi_endpoints() -> None:
    from fastapi.testclient import TestClient

    from src.api.app import app

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    if health.json()["benchmark_ready"]:
        bench = client.get("/models/benchmark")
        assert bench.status_code == 200
        assert "overall_metrics" in bench.json()
        sig = client.get("/trader-signal")
        assert sig.status_code == 200
        assert len(sig.json()["hourly_forecast"]) == 24
