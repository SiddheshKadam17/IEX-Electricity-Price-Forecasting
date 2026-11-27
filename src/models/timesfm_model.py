"""Google TimesFM (Time Series Foundation Model) zero-shot forecaster wrapper."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import timesfm

from src.config import MODELS_DIR, TIMESFM_CONTEXT_HOURS
from src.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class TimesFMForecaster(BaseForecaster):
    """Zero-shot univariate foundation forecaster using Google TimesFM 2.5 (200M PyTorch)."""

    name = "TimesFM"

    def __init__(
        self,
        repo_id: str = "google/timesfm-2.5-200m-pytorch",
        local_dir: Path | None = None,
        context_length: int = TIMESFM_CONTEXT_HOURS,
        horizon: int = 24,
        batch_size: int = 16,
    ):
        self.repo_id = repo_id
        self.local_dir = local_dir or (MODELS_DIR / "timesfm-2.5-200m-pytorch")
        self.context_length = context_length
        self.horizon = horizon
        self.batch_size = batch_size
        self.model = None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "TimesFMForecaster":
        """Load and compile pretrained TimesFM checkpoint for zero-shot inference."""
        if self.model is None:
            weights_file = self.local_dir / "model.safetensors"
            source = str(self.local_dir) if weights_file.exists() else self.repo_id
            logger.info("Loading TimesFM checkpoint from %s", source)
            self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                source,
                torch_compile=False,
            )
            self.model.compile(
                timesfm.ForecastConfig(
                    max_context=self.context_length,
                    max_horizon=self.horizon,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=True,
                    fix_quantile_crossing=True,
                )
            )
        return self

    def predict_origins(
        self,
        full_df: pd.DataFrame,
        origin_timestamps: list[pd.Timestamp],
        horizon: int = 24,
    ) -> pd.DataFrame:
        if self.model is None:
            self.fit(full_df)

        ts_to_pos = {ts: idx for idx, ts in enumerate(full_df["timestamp"])}
        valid_entries: list[tuple[pd.Timestamp, int, np.ndarray]] = []

        for origin_ts in origin_timestamps:
            if origin_ts not in ts_to_pos:
                continue
            pos = ts_to_pos[origin_ts]
            if pos + 1 + horizon > len(full_df):
                continue
            start = max(0, pos + 1 - self.context_length)
            ctx = full_df["mcp_mean"].iloc[start : pos + 1].values.astype(np.float32)
            valid_entries.append((origin_ts, pos, ctx))

        if not valid_entries:
            return pd.DataFrame()

        records = []
        for i in range(0, len(valid_entries), self.batch_size):
            batch = valid_entries[i : i + self.batch_size]
            inputs = [entry[2] for entry in batch]
            point_fc, quant_fc = self.model.forecast(horizon=horizon, inputs=inputs)

            for b_idx, (origin_ts, pos, _) in enumerate(batch):
                window = full_df.iloc[pos + 1 : pos + 1 + horizon]
                yp = np.clip(point_fc[b_idx, :horizon], 0.0, 20.0)
                # TimesFM continuous quantile head returns [mean, q10, q20, ..., q90] (shape H x 10)
                if quant_fc is not None and quant_fc.ndim == 3 and quant_fc.shape[2] >= 10:
                    q10 = np.clip(quant_fc[b_idx, :horizon, 1], 0.0, 20.0)
                    q90 = np.clip(quant_fc[b_idx, :horizon, 9], 0.0, 20.0)
                else:
                    q10 = np.clip(yp * 0.85, 0.0, 20.0)
                    q90 = np.clip(yp * 1.15, 0.0, 20.0)

                q10 = np.minimum(q10, yp)
                q90 = np.maximum(q90, yp)
                records.append(
                    pd.DataFrame(
                        {
                            "origin_ts": origin_ts,
                            "timestamp": window["timestamp"].values,
                            "horizon_h": np.arange(1, horizon + 1),
                            "y_true": window["mcp_mean"].values,
                            "y_baseline_24h": window["mcp_lag_24h"].values,
                            "y_pred": yp,
                            "q10": q10,
                            "q90": q90,
                        }
                    )
                )
        return pd.concat(records, ignore_index=True) if records else pd.DataFrame()
