"""Master data pipeline synchronizing IEX prices, weather, news, and calendar."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import MASTER_DATASET_PATH
from src.data.calendar_features import build_calendar_features
from src.data.iex_ingestion import load_and_clean_iex_hourly
from src.data.news_ingestion import fetch_news_signals_hourly
from src.data.weather_ingestion import fetch_india_weather_hourly

logger = logging.getLogger(__name__)


def build_master_dataset(
    output_path: Path = MASTER_DATASET_PATH,
    force_refresh_external: bool = False,
) -> pd.DataFrame:
    """Ingest, clean, synchronize to 1h IST granularity, and persist master dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    iex = load_and_clean_iex_hourly()
    start_date = iex["timestamp"].min().strftime("%Y-%m-%d")
    end_date = iex["timestamp"].max().strftime("%Y-%m-%d")

    weather = fetch_india_weather_hourly(
        start_date=start_date,
        end_date=end_date,
        force_refresh=force_refresh_external,
    )
    news = fetch_news_signals_hourly(
        start_date=start_date,
        end_date=end_date,
        force_refresh=force_refresh_external,
    )
    calendar = build_calendar_features(iex["timestamp"])

    master = (
        iex.merge(weather, on="timestamp", how="left")
        .merge(news, on="timestamp", how="left")
        .merge(calendar, on="timestamp", how="left")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Final defensive check: ensure zero missing numeric cells after alignment
    numeric_cols = master.select_dtypes(include=["number"]).columns
    master[numeric_cols] = master[numeric_cols].ffill().bfill().fillna(0.0)

    master.to_parquet(output_path, index=False)
    logger.info("Saved master hourly dataset (%s rows, %s cols) to %s", len(master), master.shape[1], output_path)
    return master


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_master_dataset()
    print(f"Master dataset shape: {df.shape}")
    print(f"Date range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")
