"""Kronos financial/market K-line foundation model wrapper for IEX hourly candlesticks."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import logging
import numpy as np
import pandas as pd

from src.config import KRONOS_CONTEXT_HOURS
from src.models.base import BaseForecaster
from src.models.kronos_arch import Kronos, KronosPredictor, KronosTokenizer

logger = logging.getLogger(__name__)


class KronosForecaster(BaseForecaster):
    """Probabilistic sequence forecaster treating IEX hourly MCP/MCV as K-line OHLCV bars."""

    name = "Kronos"

    def __init__(
        self,
        tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-2k",
        model_id: str = "NeoQuasar/Kronos-mini",
        context_length: int = KRONOS_CONTEXT_HOURS,
        max_context: int = 512,
        temperature: float = 0.85,
        top_p: float = 0.9,
        sample_count: int = 3,
        batch_size: int = 8,
        device: str = "cpu",
    ):
        self.tokenizer_id = tokenizer_id
        self.model_id = model_id
        self.context_length = context_length
        self.max_context = max_context
        self.temperature = temperature
        self.top_p = top_p
        self.sample_count = sample_count
        self.batch_size = batch_size
        self.device = device
        self.predictor: KronosPredictor | None = None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "KronosForecaster":
        """Load pretrained Kronos tokenizer and autoregressive Transformer from Hugging Face."""
        if self.predictor is None:
            logger.info("Loading Kronos model %s + %s", self.model_id, self.tokenizer_id)
            tokenizer = KronosTokenizer.from_pretrained(self.tokenizer_id)
            model = Kronos.from_pretrained(self.model_id)
            self.predictor = KronosPredictor(
                model=model,
                tokenizer=tokenizer,
                device=self.device,
                max_context=self.max_context,
            )
        return self

    def predict_origins(
        self,
        full_df: pd.DataFrame,
        origin_timestamps: list[pd.Timestamp],
        horizon: int = 24,
    ) -> pd.DataFrame:
        if self.predictor is None:
            self.fit(full_df)

        ts_to_pos = {ts: idx for idx, ts in enumerate(full_df["timestamp"])}
        kline_cols = ["open", "high", "low", "close", "volume", "amount"]
        entries = []

        for origin_ts in origin_timestamps:
            if origin_ts not in ts_to_pos:
                continue
            pos = ts_to_pos[origin_ts]
            if pos + 1 - self.context_length < 0 or pos + 1 + horizon > len(full_df):
                continue
            hist_slice = full_df.iloc[pos + 1 - self.context_length : pos + 1]
            fut_slice = full_df.iloc[pos + 1 : pos + 1 + horizon]
            entries.append((origin_ts, hist_slice, fut_slice))

        if not entries:
            return pd.DataFrame()

        records = []
        for i in range(0, len(entries), self.batch_size):
            batch = entries[i : i + self.batch_size]
            df_list = [e[1][kline_cols].reset_index(drop=True) for e in batch]
            x_ts_list = [e[1]["timestamp"].reset_index(drop=True) for e in batch]
            y_ts_list = [e[2]["timestamp"].reset_index(drop=True) for e in batch]

            pred_dfs = self.predictor.predict_batch(
                df_list=df_list,
                x_timestamp_list=x_ts_list,
                y_timestamp_list=y_ts_list,
                pred_len=horizon,
                T=self.temperature,
                top_p=self.top_p,
                sample_count=self.sample_count,
                verbose=False,
            )

            for (origin_ts, _, fut_slice), pred_df in zip(batch, pred_dfs):
                # Use predicted hourly OHLC mean as MCP hourly average proxy
                ohlc_mean = pred_df[["open", "high", "low", "close"]].mean(axis=1).values
                yp = np.clip(ohlc_mean, 0.0, 20.0)
                low_bound = np.clip(pred_df["low"].values, 0.0, 20.0)
                high_bound = np.clip(pred_df["high"].values, 0.0, 20.0)
                q10 = np.minimum(low_bound, yp)
                q90 = np.maximum(high_bound, yp)

                records.append(
                    pd.DataFrame(
                        {
                            "origin_ts": origin_ts,
                            "timestamp": fut_slice["timestamp"].values,
                            "horizon_h": np.arange(1, horizon + 1),
                            "y_true": fut_slice["mcp_mean"].values,
                            "y_baseline_24h": fut_slice["mcp_lag_24h"].values,
                            "y_pred": yp,
                            "q10": q10,
                            "q90": q90,
                        }
                    )
                )
        return pd.concat(records, ignore_index=True) if records else pd.DataFrame()
