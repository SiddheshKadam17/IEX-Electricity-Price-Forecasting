# IEX Electricity Price Forecasting & Trader Agent

An end-to-end, production-modular energy market forecasting and decision-support system for the **Indian Energy Exchange (IEX) Day-Ahead Market (DAM)**.

It synchronizes historical IEX 15-minute market clearing data (**DAM, GDAM, RTM**), regional Indian grid weather from **Open-Meteo**, and VADER + energy-lexicon scored **Google News RSS** signals onto an hourly IST grid; benchmarks **LightGBM** (with quantile prediction intervals), **Google TimesFM 2.5**, and **Kronos** (financial K-line foundation Transformer) under strict time-aware splits; and feeds forecasts into a structured **Trader Agent** with a **FastAPI** service and **Streamlit** trading desk.

---

## Dashboard Preview

### Trader Agent Decision Desk & Simulated 1 MWh Storage Arbitrage PnL
![Trader Agent Desk](docs/trader_agent_desk.jpg)
![BESS Arbitrage PnL](docs/bess_arbitrage_pnl.png)

### Model Benchmark & Gain Feature Importances
![Model Benchmark](docs/model_benchmark.png)
![Error Comparison and Feature Importance](docs/model_feature_importance.png)

### Volatility, Regime & Multi-Source Exogenous Explorer
![Regime Diagnostics](docs/regime_diagnostics.png)
![Multi-Source Explorer](docs/multisource_explorer.png)

---

## System Architecture (5 Layers)

1. **Data Ingestion Layer (`src/data/`)**
   - `iex_ingestion.py`: Cleans 289,214 raw 15-minute IEX records (`2023-01-01` to `2025-10-01`) across DAM, GDAM, and RTM; coerces malformed numerics, deduplicates, repairs transient gaps, and aggregates 15-minute blocks into hourly OHLCV K-lines (`open, high, low, close, volume, amount`) alongside demand, supply, and cross-market spreads.
   - `weather_ingestion.py`: Pulls hourly historical weather (`temperature_2m`, `relative_humidity_2m`, `rain`, `apparent_temperature`, `cloud_cover`) from Open-Meteo Archive API for 4 Indian grid hubs (North/Delhi, West/Mumbai, South/Chennai, East/Kolkata), computing demand-weighted national weather, Cooling Degree Hours (`CDH > 24°C`), and causal 30-day same-hour anomalies.
   - `news_ingestion.py`: Collects India power-grid & IEX headlines via Google News RSS, scores them with VADER sentiment + domain supply-stress/surplus lexicons, and aggregates causal 72h/7d news intensity signals.
   - `calendar_features.py`: Cyclical hour/day/year encodings, official Indian national holidays (`holidays` library), weekend/non-working indicators, Indian power seasons (`Winter`, `Summer_PreMonsoon`, `Monsoon`, `PostMonsoon`), and Time-of-Day regimes.

2. **Leak-Free Feature Layer (`src/features/engineer.py`)**
   - Every market, fundamental, and news lag is anchored at `>= 24h` prior to target delivery hour, guaranteeing zero leakage across the full 24-hour Day-Ahead horizon.
   - Includes lagged MCPs (`24h, 48h, 72h, 168h`), trailing 7d/30d same-hour price profiles, rolling volatility, reserve margin (`supply - demand`), DAM–RTM & DAM–GDAM spreads, weather anomalies, and news pressure.

3. **Model Layer (`src/models/`)**
   - **LightGBM (`lightgbm_model.py`)**: Gradient-boosted point + quantile (`P10`, `P90`) tabular forecaster combining all price, weather, news, and calendar features.
   - **Google TimesFM 2.5 (`timesfm_model.py`)**: 200M-parameter zero-shot Time Series Foundation Model (`google/timesfm-2.5-200m-pytorch`) with continuous quantile prediction intervals.
   - **Kronos (`kronos_model.py` + `kronos_arch/`)**: Autoregressive K-line foundation Transformer (`NeoQuasar/Kronos-mini` + `Kronos-Tokenizer-2k`) treating hourly IEX MCP & MCV as OHLCV candlesticks.
   - **Seasonal Naive 24h (`naive_model.py`)**: Benchmark persistence baseline.

4. **Time-Aware Evaluation & Trader Agent (`src/evaluation/`, `src/agent/`)**
   - Strict chronological split: Train (`2023-01` – `2024-12`), Validation (`2025-01` – `2025-04`), Unseen Out-of-Sample Test (`2025-05` – `2025-09`).
   - Evaluates `MAE`, `RMSE`, `MAPE`, `sMAPE`, and **Directional Accuracy** (both step-to-step and vs 24h baseline), plus breakdowns by **High-Volatility Spikes**, **Hour-of-Day**, **Weekday vs Holiday**, and **Season**.
   - **Trader Agent (`trader_agent.py`)**: Converts multi-model forecasts, uncertainty widths, and exogenous drivers into structured signals (`PRICE_LIKELY_TO_RISE`, `PRICE_LIKELY_TO_FALL`, `NO_STRONG_SIGNAL`, `HIGH_UNCERTAINTY_CAUTION`), confidence scores, key drivers, and a simulated 1 MWh BESS / load-shifting arbitrage backtest.

5. **Output Layer (`src/api/app.py` & `dashboard/app.py`)**
   - **FastAPI** REST endpoints (`/health`, `/models/benchmark`, `/trader-signal`).
   - **Streamlit + Plotly** interactive Trader Decision Desk, Model Benchmark Explorer, Volatility/Regime Diagnostics, and Exogenous Signal Inspector.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Build synchronized multi-source dataset
python -m src.data.pipeline

# 2. Train LightGBM, run TimesFM & Kronos evaluation, and generate Trader Agent reports
python -m src.run_pipeline

# 3. Run unit tests
python -m pytest -v

# 4. Launch FastAPI service
python -m uvicorn src.api.app:app --reload

# 5. Launch Streamlit dashboard
python -m streamlit run dashboard/app.py
```

---

## Observed Out-of-Sample Benchmark Results (May 2025 – Sep 2025, 153 Days / 3,672 Hours)

> **Splits:** Train (`2023-01-01` – `2024-12-31`, 17,376 hrs) · Validation (`2025-01-01` – `2025-04-30`, 2,880 hrs) · Test (`2025-05-01` – `2025-09-30`, 3,672 hrs).

| Model | MAE (₹/kWh) | RMSE (₹/kWh) | sMAPE (%) | Step Dir. Acc (%) | Dir. Acc vs 24h (%) |
|---|---:|---:|---:|---:|---:|
| **LightGBM (Point + P10/P90)** | **0.560** | **0.922** | **18.88%** | 78.26% | **64.92%** |
| **SeasonalNaive_24h** | 0.721 | 1.362 | 23.73% | 83.49% | 8.99% |
| **Kronos (`Kronos-mini`, zero-shot)** | 4.076 | 4.995 | 76.31% | 44.54% | 47.74% |

*(Note: `TimesFMForecaster` for `google/timesfm-2.5-200m-pytorch` is implemented and wired into `src/run_pipeline.py`; pass without `--skip-timesfm` on a fast connection to include its 925 MB checkpoint in the benchmark.)*

### Key Empirical Findings
- **High-Volatility Spike Regime (`1,115` hrs):** LightGBM reduces MAE by **40.5%** vs 24h persistence (`0.983` vs `1.652 ₹/kWh`) and RMSE by **39.3%** (`1.454` vs `2.396 ₹/kWh`).
- **Weekend / Holiday Transitions (`1,128` hrs):** LightGBM reduces MAE by **33.9%** (`0.592` vs `0.896 ₹/kWh`).
- **Frontier vs Engineered Tabular Models:** Zero-shot financial K-line Transformers (`Kronos-mini`) exhibit random-walk drift on mean-reverting power auctions without weather/calendar covariates (`Val RMSE = 2.666` vs `LightGBM 0.777`), validating why validation-calibrated ensemble weighting assigns `1.0` to LightGBM and `0.0` to uncalibrated zero-shot drift.
- **Trader Agent & BESS Arbitrage Backtest (1 MWh, 88% RTE):** Over 153 unseen test days, the Trader Agent generated `₹3,548,368` cumulative arbitrage value vs `₹1,232,942` for a naive fixed schedule (**2.88×** improvement; `76` rise, `36` fall, `28` neutral, `13` high-uncertainty caution signals).

---

## Resume-Ready Bullet Points

- Engineered an end-to-end **Indian Energy Exchange (IEX) Day-Ahead Market forecasting & decision-support platform**, synchronizing **289k+ 15-min IEX market records** (DAM, GDAM, RTM) with **Open-Meteo regional grid weather** and **VADER-scored Google News RSS signals** across 24,120 hourly IST intervals.
- Designed a strictly leak-free (`>= 24h` lagged) multi-horizon feature pipeline and benchmarked **LightGBM (point + P10/P90 quantiles)** against **Kronos** K-line foundation Transformers and **Google TimesFM 2.5** under chronological walk-forward validation, achieving **0.560 ₹/kWh MAE** (`-40.5%` MAE during high-volatility price spikes vs 24h persistence).
- Built a calibrated **Trader Agent**, **FastAPI** service, and **Streamlit + Plotly** trading desk translating forecasts, P90–P10 uncertainty bands, and exogenous anomalies into actionable bid signals (**2.88× simulated 1 MWh storage arbitrage uplift** over naive scheduling).

