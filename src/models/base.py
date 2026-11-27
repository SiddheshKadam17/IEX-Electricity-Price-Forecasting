"""Common model interface and forecast data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass
class ForecastBatch:
    """Standardized 24-hour-ahead forecast predictions across models."""

    model_name: str
    predictions: pd.DataFrame  # columns: origin_ts, timestamp, y_true, y_pred, q10, q90


class BaseForecaster(ABC):
    """Unified interface so all models run on identical splits and 24h horizons."""

    name: str = "base"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "BaseForecaster":
        """Fit or load the model on strictly historical data."""

    @abstractmethod
    def predict_origins(
        self,
        full_df: pd.DataFrame,
        origin_timestamps: list[pd.Timestamp],
        horizon: int = 24,
    ) -> pd.DataFrame:
        """Forecast `horizon` hours ahead starting after each origin timestamp."""
