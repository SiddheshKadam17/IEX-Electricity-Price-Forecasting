# IEX Electricity Price Forecasting & Trader Agent

Forecasting Day-Ahead Market (DAM) clearing prices on the Indian Energy Exchange (IEX) and turning those predictions into simple buy/sell/hold signals for power traders and battery storage scheduling.

## Dashboard

![Trader Agent Desk](docs/trader_agent_desk.jpg)
![BESS Arbitrage PnL](docs/bess_arbitrage_pnl.png)
![Model Benchmark](docs/model_benchmark.png)
![Error Comparison and Feature Importance](docs/model_feature_importance.png)
![Regime Diagnostics](docs/regime_diagnostics.png)
![Multi-Source Explorer](docs/multisource_explorer.png)

## Overview

- **Data (`src/data/`):** Combines 15-minute IEX market data (DAM, GDAM, RTM from Jan 2023 to Oct 2025) resampled to hourly OHLCV bars, regional weather from Open-Meteo (Delhi, Mumbai, Chennai, Kolkata), Indian holiday/calendar features, and news sentiment scored from Google News RSS using VADER.
- **Features (`src/features/engineer.py`):** Builds lagged price, rolling volatility, demand/supply balance, cross-market spreads, weather anomalies, and news signals using `>= 24h` lags so future prices never leak into the 24-hour forecast window.
- **Models (`src/models/`):** Evaluates **LightGBM** (with P10/P90 quantile bounds), **Kronos** (`Kronos-mini` K-line Transformer), and a **24h Seasonal Naive** baseline on the same time-ordered splits (`TimesFM 2.5` is also implemented in `timesfm_model.py`).
- **Trader Agent & Serving (`src/agent/`, `src/api/`, `dashboard/`):** Translates 24-hour forecasts and uncertainty bands into directional signals (`PRICE_LIKELY_TO_RISE`, `PRICE_LIKELY_TO_FALL`, `NO_STRONG_SIGNAL`, `HIGH_UNCERTAINTY_CAUTION`), simulates a 1 MWh storage arbitrage backtest, and serves results via FastAPI and Streamlit.

## Evaluation Results (May–Sep 2025, 153 Days)

Trained on `2023-01` – `2024-12` (17,376 hours), validated on `2025-01` – `2025-04` (2,880 hours), and tested on `2025-05` – `2025-09` (3,672 hours):

| Model | MAE (₹/kWh) | RMSE (₹/kWh) | sMAPE | Dir. Accuracy (vs 24h) |
|---|---:|---:|---:|---:|
| **LightGBM** | **0.560** | **0.922** | **18.88%** | **64.92%** |
| Seasonal Naive (24h) | 0.721 | 1.362 | 23.73% | 8.99% |
| Kronos (`Kronos-mini`, zero-shot) | 4.076 | 4.995 | 76.31% | 47.74% |

- During high-volatility price spikes (1,115 test hours), LightGBM reduces MAE by 40.5% over the 24h naive baseline (`0.983` vs `1.652 ₹/kWh`).
- Zero-shot `Kronos-mini` (pre-trained on financial candlesticks without weather or calendar inputs) drifts on mean-reverting power auctions, so validation-based weighting assigns weight `1.0` to LightGBM.
- In a simulated 1 MWh battery arbitrage backtest (88% round-trip efficiency), acting on the forecasted peak/trough spread generated `₹3,548,368` vs `₹1,232,942` for a fixed daily schedule.

## Project Structure

```text
├── dashboard/app.py          # Streamlit dashboard
├── src/
│   ├── data/                 # IEX, Open-Meteo weather, news RSS, calendar ingestion
│   ├── features/             # Causal >=24h lag feature engineering
│   ├── models/               # LightGBM, TimesFM, Kronos, Seasonal Naive
│   ├── evaluation/           # Overall + volatility/hour/season metrics
│   ├── agent/                # Trader Agent signal logic & BESS backtest
│   ├── api/app.py            # FastAPI endpoints
│   └── run_pipeline.py       # End-to-end training & evaluation script
└── tests/test_pipeline.py    # Unit & API tests
```

## Setup & Usage

```bash
pip install -r requirements.txt

# Build hourly dataset
python -m src.data.pipeline

# Train models, evaluate, and generate reports (--skip-timesfm skips 925 MB checkpoint download)
python -m src.run_pipeline --skip-timesfm

# Run tests
python -m pytest -v

# Start FastAPI server (http://127.0.0.1:8000/docs)
python -m uvicorn src.api.app:app --reload

# Start Streamlit dashboard (http://localhost:8501)
python -m streamlit run dashboard/app.py
```
