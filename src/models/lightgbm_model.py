"""LightGBM multi-feature & quantile forecaster for IEX electricity prices."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.engineer import BASE_FEATURE_COLUMNS
from src.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class LightGBMForecaster(BaseForecaster):
    """Tabular gradient-boosted forecaster combining price, weather, news, and calendar signals."""

    name = "LightGBM"

    def __init__(self, feature_cols: list[str] | None = None, random_state: int = 42):
        self.feature_cols = feature_cols or BASE_FEATURE_COLUMNS
        self.random_state = random_state
        self.point_model: lgb.LGBMRegressor | None = None
        self.q10_model: lgb.LGBMRegressor | None = None
        self.q90_model: lgb.LGBMRegressor | None = None
        self.feature_importance_: pd.DataFrame | None = None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "LightGBMForecaster":
        X_train = train_df[self.feature_cols]
        y_train = train_df["mcp_mean"].values

        common_params = {
            "n_estimators": 1200,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "subsample_for_bin": 50000,
            "colsample_bytree": 0.85,
            "subsample": 0.85,
            "subsample_freq": 1,
            "min_child_samples": 30,
            "reg_alpha": 0.2,
            "reg_lambda": 1.0,
            "random_state": self.random_state,
            "n_jobs": -1,
            "verbose": -1,
        }

        callbacks = []
        eval_set = None
        if val_df is not None and len(val_df) > 0:
            X_val = val_df[self.feature_cols]
            y_val = val_df["mcp_mean"].values
            eval_set = [(X_val, y_val)]
            callbacks = [lgb.early_stopping(stopping_rounds=60, verbose=False)]

        self.point_model = lgb.LGBMRegressor(objective="regression", **common_params)
        self.point_model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            callbacks=callbacks if eval_set else None,
        )

        # Quantile models for prediction uncertainty bands (P10 / P90)
        q_params = {**common_params, "n_estimators": min(600, self.point_model.best_iteration_ or 500)}
        self.q10_model = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **q_params)
        self.q10_model.fit(X_train, y_train)

        self.q90_model = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **q_params)
        self.q90_model.fit(X_train, y_train)

        self.feature_importance_ = (
            pd.DataFrame(
                {
                    "feature": self.feature_cols,
                    "importance_gain": self.point_model.booster_.feature_importance(
                        importance_type="gain"
                    ),
                    "importance_split": self.point_model.feature_importances_,
                }
            )
            .sort_values("importance_gain", ascending=False)
            .reset_index(drop=True)
        )
        logger.info("Trained LightGBM (best_iteration=%s)", self.point_model.best_iteration_)
        return self

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict point, q10, and q90 for any feature-engineered DataFrame."""
        if self.point_model is None or self.q10_model is None or self.q90_model is None:
            raise RuntimeError("LightGBMForecaster must be fit before calling predict.")
        X = df[self.feature_cols]
        y_pred = np.clip(self.point_model.predict(X), 0.0, 20.0)
        q10 = np.clip(self.q10_model.predict(X), 0.0, 20.0)
        q90 = np.clip(self.q90_model.predict(X), 0.0, 20.0)
        # Enforce non-crossing quantiles
        q10_clean = np.minimum(q10, y_pred)
        q90_clean = np.maximum(q90, y_pred)
        return pd.DataFrame({"y_pred": y_pred, "q10": q10_clean, "q90": q90_clean}, index=df.index)

    def predict_origins(
        self,
        full_df: pd.DataFrame,
        origin_timestamps: list[pd.Timestamp],
        horizon: int = 24,
    ) -> pd.DataFrame:
        """Evaluate on the exact same 24h windows following each `origin_ts`."""
        ts_to_pos = {ts: idx for idx, ts in enumerate(full_df["timestamp"])}
        records = []
        for origin_ts in origin_timestamps:
            if origin_ts not in ts_to_pos:
                continue
            pos = ts_to_pos[origin_ts]
            window = full_df.iloc[pos + 1 : pos + 1 + horizon].copy()
            if len(window) < horizon:
                continue
            preds = self.predict_frame(window)
            window_out = pd.DataFrame(
                {
                    "origin_ts": origin_ts,
                    "timestamp": window["timestamp"].values,
                    "horizon_h": np.arange(1, horizon + 1),
                    "y_true": window["mcp_mean"].values,
                    "y_baseline_24h": window["mcp_lag_24h"].values,
                    "y_pred": preds["y_pred"].values,
                    "q10": preds["q10"].values,
                    "q90": preds["q90"].values,
                }
            )
            records.append(window_out)
        return pd.concat(records, ignore_index=True) if records else pd.DataFrame()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "feature_cols": self.feature_cols,
                "point_model": self.point_model,
                "q10_model": self.q10_model,
                "q90_model": self.q90_model,
                "feature_importance": self.feature_importance_,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "LightGBMForecaster":
        payload = joblib.load(path)
        obj = cls(feature_cols=payload["feature_cols"])
        obj.point_model = payload["point_model"]
        obj.q10_model = payload["q10_model"]
        obj.q90_model = payload["q90_model"]
        obj.feature_importance_ = payload["feature_importance"]
        return obj
