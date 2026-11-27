"""Configuration constants and paths for the IEX forecasting system."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

IEX_RAW_URL = (
    "https://raw.githubusercontent.com/divyeshBhartiya/IEXInsiderMCP/main/IEX_Market_Data.csv"
)
IEX_RAW_PATH = RAW_DATA_DIR / "IEX_Market_Data.csv"
WEATHER_RAW_PATH = RAW_DATA_DIR / "weather_india_hourly.parquet"
NEWS_RAW_PATH = RAW_DATA_DIR / "news_signals_hourly.parquet"
MASTER_DATASET_PATH = PROCESSED_DATA_DIR / "iex_hourly_master.parquet"
FEATURE_DATASET_PATH = PROCESSED_DATA_DIR / "iex_hourly_features.parquet"

# Major Indian regional grid demand hubs for Open-Meteo historical weather
INDIA_GRID_HUBS = {
    "north_delhi": {"lat": 28.6139, "lon": 77.2090, "weight": 0.30, "region": "NR"},
    "west_mumbai": {"lat": 19.0760, "lon": 72.8777, "weight": 0.32, "region": "WR"},
    "south_chennai": {"lat": 13.0827, "lon": 80.2707, "weight": 0.24, "region": "SR"},
    "east_kolkata": {"lat": 22.5726, "lon": 88.3639, "weight": 0.14, "region": "ER"},
}

# Strict time-aware splits (no random shuffling)
TRAIN_END = "2024-12-31 23:00:00"
VAL_START = "2025-01-01 00:00:00"
VAL_END = "2025-04-30 23:00:00"
TEST_START = "2025-05-01 00:00:00"
TEST_END = "2025-09-30 23:00:00"

FORECAST_HORIZON_HOURS = 24
KRONOS_CONTEXT_HOURS = 336  # 14 days of hourly K-lines (<= 512 max_context)
TIMESFM_CONTEXT_HOURS = 512
