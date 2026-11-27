"""End-to-end training, multi-model evaluation, and Trader Agent execution pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.agent.trader_agent import IEXTraderAgent, simulate_bess_arbitrage_backtest
from src.config import (
    FORECAST_HORIZON_HOURS,
    MASTER_DATASET_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
)
from src.data.pipeline import build_master_dataset
from src.evaluation.metrics import compute_metrics, evaluate_by_conditions
from src.features.engineer import engineer_features
from src.models.kronos_model import KronosForecaster
from src.models.lightgbm_model import LightGBMForecaster
from src.models.naive_model import SeasonalNaiveForecaster
from src.models.timesfm_model import TimesFMForecaster

logger = logging.getLogger(__name__)


def select_daily_origins(
    df: pd.DataFrame,
    start_ts: str,
    end_ts: str,
    origin_hour: int = 23,
    horizon: int = FORECAST_HORIZON_HOURS,
) -> list[pd.Timestamp]:
    """Select chronological daily forecast origins so each predicts next-day 00:00..23:00."""
    # Anchor origin at 23:00 of D-1 to forecast all 24 hours of day D (00:00..23:00)
    start_origin = pd.Timestamp(start_ts) - pd.Timedelta(hours=1)
    end_origin = pd.Timestamp(end_ts) - pd.Timedelta(hours=horizon)
    candidates = df[
        (df["timestamp"] >= start_origin)
        & (df["timestamp"] <= end_origin)
        & (df["timestamp"].dt.hour == origin_hour)
    ]["timestamp"].tolist()
    return candidates


def run_all(
    max_test_origins: int | None = None,
    skip_kronos: bool = False,
    skip_timesfm: bool = False,
) -> dict:
    """Execute ingestion -> features -> train/eval -> Trader Agent -> reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if MASTER_DATASET_PATH.exists():
        master_df = pd.read_parquet(MASTER_DATASET_PATH)
    else:
        master_df = build_master_dataset()

    feat_df = engineer_features(master_df, save=True)
    feat_df["timestamp"] = pd.to_datetime(feat_df["timestamp"])

    train_df = feat_df[feat_df["timestamp"] <= pd.Timestamp(TRAIN_END)].copy()
    val_df = feat_df[
        (feat_df["timestamp"] >= pd.Timestamp(VAL_START))
        & (feat_df["timestamp"] <= pd.Timestamp(VAL_END))
    ].copy()

    origins = select_daily_origins(feat_df, TEST_START, TEST_END, horizon=FORECAST_HORIZON_HOURS)
    if max_test_origins and len(origins) > max_test_origins:
        # Evenly sample across the full test window to preserve seasonal coverage
        idx = np.linspace(0, len(origins) - 1, max_test_origins, dtype=int)
        origins = [origins[i] for i in idx]

    logger.info(
        "Splits: train=%d rows, val=%d rows, test_origins=%d (%s -> %s)",
        len(train_df),
        len(val_df),
        len(origins),
        origins[0],
        origins[-1],
    )

    # 1. Fit & predict LightGBM
    t0 = time.time()
    lgbm = LightGBMForecaster()
    lgbm.fit(train_df, val_df)
    lgbm.save(MODELS_DIR / "lightgbm_iex.joblib")
    if lgbm.feature_importance_ is not None:
        lgbm.feature_importance_.to_csv(REPORTS_DIR / "lgbm_feature_importance.csv", index=False)
    lgbm_preds = lgbm.predict_origins(feat_df, origins, horizon=FORECAST_HORIZON_HOURS)
    logger.info("LightGBM done in %.1fs (%d rows)", time.time() - t0, len(lgbm_preds))

    # 2. Naive 24h baseline
    naive = SeasonalNaiveForecaster().fit(train_df)
    naive_preds = naive.predict_origins(feat_df, origins, horizon=FORECAST_HORIZON_HOURS)

    model_preds: dict[str, pd.DataFrame] = {
        "SeasonalNaive_24h": naive_preds,
        "LightGBM": lgbm_preds,
    }

    # 3. TimesFM zero-shot (cached if already computed for same origin count)
    cache_dir = REPORTS_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tfm_cache = cache_dir / f"timesfm_preds_{len(origins)}.parquet"
    if not skip_timesfm:
        if tfm_cache.exists():
            tfm_preds = pd.read_parquet(tfm_cache)
            tfm_preds["origin_ts"] = pd.to_datetime(tfm_preds["origin_ts"])
            tfm_preds["timestamp"] = pd.to_datetime(tfm_preds["timestamp"])
            logger.info("Loaded cached TimesFM predictions (%d rows)", len(tfm_preds))
        else:
            t0 = time.time()
            tfm = TimesFMForecaster(horizon=FORECAST_HORIZON_HOURS, batch_size=16).fit(train_df)
            tfm_preds = tfm.predict_origins(feat_df, origins, horizon=FORECAST_HORIZON_HOURS)
            tfm_preds.to_parquet(tfm_cache, index=False)
            logger.info("TimesFM done in %.1fs (%d rows)", time.time() - t0, len(tfm_preds))
        model_preds["TimesFM"] = tfm_preds

    # 4. Kronos K-line sequence model (cached if already computed for same origin count)
    kronos_cache = cache_dir / f"kronos_preds_{len(origins)}.parquet"
    if not skip_kronos:
        if kronos_cache.exists():
            kronos_preds = pd.read_parquet(kronos_cache)
            kronos_preds["origin_ts"] = pd.to_datetime(kronos_preds["origin_ts"])
            kronos_preds["timestamp"] = pd.to_datetime(kronos_preds["timestamp"])
            logger.info("Loaded cached Kronos predictions (%d rows)", len(kronos_preds))
        else:
            t0 = time.time()
            kronos = KronosForecaster(temperature=0.15, top_p=0.7, sample_count=2, batch_size=16).fit(train_df)
            kronos_preds = kronos.predict_origins(feat_df, origins, horizon=FORECAST_HORIZON_HOURS)
            kronos_preds.to_parquet(kronos_cache, index=False)
            logger.info("Kronos done in %.1fs (%d rows)", time.time() - t0, len(kronos_preds))
        model_preds["Kronos"] = kronos_preds

    # Validation-calibrated ensemble weights (strictly fit on val_df before touching test set)
    val_origins = select_daily_origins(feat_df, VAL_START, VAL_END, horizon=FORECAST_HORIZON_HOURS)
    val_sample = val_origins[::4] if len(val_origins) > 25 else val_origins
    val_naive = naive.predict_origins(feat_df, val_sample, horizon=FORECAST_HORIZON_HOURS)
    naive_val_rmse = compute_metrics(val_naive["y_true"].values, val_naive["y_pred"].values)["rmse"]

    val_rmses: dict[str, float] = {}
    val_lgbm = lgbm.predict_origins(feat_df, val_sample, horizon=FORECAST_HORIZON_HOURS)
    val_rmses["LightGBM"] = compute_metrics(val_lgbm["y_true"].values, val_lgbm["y_pred"].values)["rmse"]

    if "TimesFM" in model_preds and not model_preds["TimesFM"].empty:
        val_tfm_cache = cache_dir / "val_timesfm.parquet"
        if val_tfm_cache.exists():
            val_tfm = pd.read_parquet(val_tfm_cache)
        else:
            tfm_model = TimesFMForecaster(horizon=FORECAST_HORIZON_HOURS, batch_size=16).fit(train_df)
            val_tfm = tfm_model.predict_origins(feat_df, val_sample, horizon=FORECAST_HORIZON_HOURS)
            val_tfm.to_parquet(val_tfm_cache, index=False)
        val_rmses["TimesFM"] = compute_metrics(val_tfm["y_true"].values, val_tfm["y_pred"].values)["rmse"]

    if "Kronos" in model_preds and not model_preds["Kronos"].empty:
        val_k_cache = cache_dir / "val_kronos.parquet"
        if val_k_cache.exists():
            val_k = pd.read_parquet(val_k_cache)
        else:
            k_val_sample = val_sample[:: max(1, len(val_sample) // 8)][:8]
            kronos_model = KronosForecaster(temperature=0.15, top_p=0.7, sample_count=2, batch_size=16).fit(train_df)
            val_k = kronos_model.predict_origins(feat_df, k_val_sample, horizon=FORECAST_HORIZON_HOURS)
            val_k.to_parquet(val_k_cache, index=False)
        val_rmses["Kronos"] = compute_metrics(val_k["y_true"].values, val_k["y_pred"].values)["rmse"]

    raw_weights = {
        m_name: (1.0 / max(rmse, 1e-4)) ** 3 if rmse <= 1.25 * naive_val_rmse else 0.0
        for m_name, rmse in val_rmses.items()
    }
    if sum(raw_weights.values()) == 0.0:
        best_m = min(val_rmses, key=lambda k: val_rmses[k])
        raw_weights[best_m] = 1.0
    w_norm = sum(raw_weights.values())
    calibrated_weights = {k: round(v / w_norm, 4) for k, v in raw_weights.items()}
    logger.info("Validation RMSEs: %s | Calibrated ensemble weights: %s", val_rmses, calibrated_weights)

    # Merge all model outputs on (origin_ts, timestamp, horizon_h)
    merged = lgbm_preds[
        ["origin_ts", "timestamp", "horizon_h", "y_true", "y_baseline_24h", "y_pred", "q10", "q90"]
    ].rename(columns={"y_pred": "lightgbm_pred", "q10": "lgbm_q10", "q90": "lgbm_q90"})

    merged = merged.merge(
        naive_preds[["origin_ts", "timestamp", "y_pred"]].rename(
            columns={"y_pred": "naive_pred"}
        ),
        on=["origin_ts", "timestamp"],
        how="left",
    )

    col_map = {"LightGBM": ("lightgbm_pred", "lgbm_q10", "lgbm_q90")}

    if "TimesFM" in model_preds and not model_preds["TimesFM"].empty:
        merged = merged.merge(
            model_preds["TimesFM"][["origin_ts", "timestamp", "y_pred", "q10", "q90"]].rename(
                columns={"y_pred": "timesfm_pred", "q10": "tfm_q10", "q90": "tfm_q90"}
            ),
            on=["origin_ts", "timestamp"],
            how="left",
        )
        col_map["TimesFM"] = ("timesfm_pred", "tfm_q10", "tfm_q90")

    if "Kronos" in model_preds and not model_preds["Kronos"].empty:
        merged = merged.merge(
            model_preds["Kronos"][["origin_ts", "timestamp", "y_pred", "q10", "q90"]].rename(
                columns={"y_pred": "kronos_pred", "q10": "kronos_q10", "q90": "kronos_q90"}
            ),
            on=["origin_ts", "timestamp"],
            how="left",
        )
        col_map["Kronos"] = ("kronos_pred", "kronos_q10", "kronos_q90")

    merged["ensemble_pred"] = sum(
        merged[col_map[m][0]] * calibrated_weights.get(m, 0.0) for m in col_map
    )
    merged["q10"] = sum(
        merged[col_map[m][1]] * calibrated_weights.get(m, 0.0) for m in col_map
    )
    merged["q90"] = sum(
        merged[col_map[m][2]] * calibrated_weights.get(m, 0.0) for m in col_map
    )

    # Enrich merged frame with calendar/regime metadata for condition diagnostics
    meta_cols = ["timestamp", "hour", "is_non_working_day", "season", "tod_regime"]
    merged = merged.merge(feat_df[meta_cols], on="timestamp", how="left")
    merged.to_parquet(REPORTS_DIR / "test_predictions_all_models.parquet", index=False)

    # Compute model comparison metrics
    pred_col_map = {
        "SeasonalNaive_24h": "naive_pred",
        "LightGBM": "lightgbm_pred",
        "Ensemble": "ensemble_pred",
    }
    if "timesfm_pred" in merged.columns:
        pred_col_map["TimesFM"] = "timesfm_pred"
    if "kronos_pred" in merged.columns:
        pred_col_map["Kronos"] = "kronos_pred"

    overall_metrics = {}
    condition_tables: dict[str, list[pd.DataFrame]] = {
        "by_volatility": [],
        "by_hour": [],
        "by_day_type": [],
        "by_season": [],
    }
    for m_name, p_col in pred_col_map.items():
        overall_metrics[m_name] = compute_metrics(
            merged["y_true"].values,
            merged[p_col].values,
            merged["y_baseline_24h"].values,
        )
        conds = evaluate_by_conditions(merged, p_col)
        for cond_key, cond_df in conds.items():
            cond_df["model"] = m_name
            condition_tables[cond_key].append(cond_df)

    for cond_key, frames in condition_tables.items():
        pd.concat(frames, ignore_index=True).to_csv(
            REPORTS_DIR / f"eval_{cond_key}.csv", index=False
        )

    # Run Trader Agent across all test origins
    agent = IEXTraderAgent()
    feat_by_ts = feat_df.set_index("timestamp")
    signal_rows = []
    for origin_ts, win in merged.groupby("origin_ts"):
        win = win.sort_values("horizon_h")
        ctx_row = feat_by_ts.loc[origin_ts]
        m_dict = {
            "LightGBM": pd.DataFrame(
                {
                    "y_pred": win["lightgbm_pred"].values,
                    "q10": win["lgbm_q10"].values,
                    "q90": win["lgbm_q90"].values,
                }
            )
        }
        if "timesfm_pred" in win.columns:
            m_dict["TimesFM"] = pd.DataFrame(
                {
                    "y_pred": win["timesfm_pred"].values,
                    "q10": win["tfm_q10"].values,
                    "q90": win["tfm_q90"].values,
                }
            )
        if "kronos_pred" in win.columns:
            m_dict["Kronos"] = pd.DataFrame(
                {
                    "y_pred": win["kronos_pred"].values,
                    "q10": win["kronos_q10"].values,
                    "q90": win["kronos_q90"].values,
                }
            )
        sig = agent.evaluate_window(origin_ts, m_dict, ctx_row, weights=calibrated_weights)
        d = sig.to_dict()
        d["key_drivers"] = " | ".join(sig.key_drivers)
        signal_rows.append(d)

    signals_df = pd.DataFrame(signal_rows)
    signals_df.to_parquet(REPORTS_DIR / "daily_trader_signals.parquet", index=False)

    # BESS arbitrage / load-shifting backtest
    bess = simulate_bess_arbitrage_backtest(merged, pred_col="ensemble_pred")
    bess["daily_pnl"].to_parquet(REPORTS_DIR / "bess_backtest.parquet", index=False)

    summary = {
        "dataset": {
            "total_hourly_rows": int(len(feat_df)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_origins": int(len(origins)),
            "test_hours": int(len(merged)),
            "test_start": str(merged["timestamp"].min()),
            "test_end": str(merged["timestamp"].max()),
        },
        "validation_calibration": {
            "naive_val_rmse": round(naive_val_rmse, 4),
            "model_val_rmse": {k: round(v, 4) for k, v in val_rmses.items()},
            "calibrated_ensemble_weights": calibrated_weights,
        },
        "overall_metrics": overall_metrics,
        "trader_agent_signal_counts": signals_df["signal"].value_counts().to_dict(),
        "bess_arbitrage_backtest": {
            "total_days": bess["total_days"],
            "active_trade_days": bess["active_trade_days"],
            "total_agent_pnl_rs": round(bess["total_agent_pnl_rs"], 2),
            "total_naive_pnl_rs": round(bess["total_naive_pnl_rs"], 2),
            "win_rate_pct": round(bess["win_rate_pct"], 2),
            "avg_daily_pnl_rs": round(bess["avg_daily_pnl_rs"], 2),
        },
    }
    (REPORTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Pipeline completed! Summary saved to %s", REPORTS_DIR / "benchmark_summary.json")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run IEX Forecasting & Trader Agent Pipeline")
    parser.add_argument("--max-test-origins", type=int, default=None)
    parser.add_argument("--skip-kronos", action="store_true")
    parser.add_argument("--skip-timesfm", action="store_true")
    args = parser.parse_args()
    out = run_all(
        max_test_origins=args.max_test_origins,
        skip_kronos=args.skip_kronos,
        skip_timesfm=args.skip_timesfm,
    )
    print(json.dumps(out, indent=2))
