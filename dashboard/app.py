"""Interactive Streamlit dashboard for IEX Electricity Price Forecasting & Trader Agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_DATASET_PATH, RAW_DATA_DIR, REPORTS_DIR

st.set_page_config(
    page_title="IEX Power Price Forecasting & Trader Agent",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .signal-card {
        padding: 1.1rem 1.3rem;
        border-radius: 0.75rem;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 1rem;
    }
    .bullish { background: linear-gradient(135deg, rgba(16,185,129,0.14), rgba(16,185,129,0.04)); border-left: 5px solid #10b981; }
    .bearish { background: linear-gradient(135deg, rgba(239,68,68,0.14), rgba(239,68,68,0.04)); border-left: 5px solid #ef4444; }
    .neutral { background: linear-gradient(135deg, rgba(59,130,246,0.14), rgba(59,130,246,0.04)); border-left: 5px solid #3b82f6; }
    .caution { background: linear-gradient(135deg, rgba(245,158,11,0.16), rgba(245,158,11,0.04)); border-left: 5px solid #f59e0b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts():
    preds = pd.read_parquet(REPORTS_DIR / "test_predictions_all_models.parquet")
    preds["origin_ts"] = pd.to_datetime(preds["origin_ts"])
    preds["timestamp"] = pd.to_datetime(preds["timestamp"])

    signals = pd.read_parquet(REPORTS_DIR / "daily_trader_signals.parquet")
    summary = json.loads((REPORTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    bess = pd.read_parquet(REPORTS_DIR / "bess_backtest.parquet")
    bess["origin_ts"] = pd.to_datetime(bess["origin_ts"])
    feat_df = pd.read_parquet(FEATURE_DATASET_PATH)
    feat_df["timestamp"] = pd.to_datetime(feat_df["timestamp"])
    imp = pd.read_csv(REPORTS_DIR / "lgbm_feature_importance.csv")
    return preds, signals, summary, bess, feat_df, imp


st.title("⚡ IEX Day-Ahead Electricity Price Forecasting & Trader Agent")
st.caption(
    "Multi-source Indian Energy Exchange (DAM) forecasting benchmarking LightGBM, Google TimesFM 2.5, "
    "and Kronos K-line Transformers with a structured Trader Decision-Support Layer."
)

if not (REPORTS_DIR / "benchmark_summary.json").exists():
    st.error(
        "Evaluation artifacts not found yet. Run `python -m src.run_pipeline` from the project root first."
    )
    st.stop()

preds_df, signals_df, summary, bess_df, feat_df, imp_df = load_artifacts()
overall = summary["overall_metrics"]
bess_meta = summary["bess_arbitrage_backtest"]

# Top KPI row
best_model = min(overall.items(), key=lambda kv: kv[1]["mae"])
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Best Single/Ensemble MAE", f"₹{best_model[1]['mae']:.3f}/kWh", best_model[0])
k2.metric(
    "Directional Acc (vs 24h)",
    f"{best_model[1].get('directional_acc_vs_24h_pct', 0):.1f}%",
    f"Step Acc: {best_model[1]['directional_acc_step_pct']:.1f}%",
)
k3.metric(
    "Out-of-Sample Test Window",
    f"{summary['dataset']['test_origins']} Days",
    f"{summary['dataset']['test_hours']:,} Hours (May–Sep 2025)",
)
k4.metric(
    "Simulated BESS Desk PnL",
    f"₹{bess_meta['total_agent_pnl_rs']:,.0f}",
    f"vs Naive: ₹{bess_meta['total_naive_pnl_rs']:,.0f}",
)
k5.metric(
    "Agent Win Rate",
    f"{bess_meta['win_rate_pct']:.1f}%",
    f"{bess_meta['active_trade_days']}/{bess_meta['total_days']} active days",
)

tab_trader, tab_bench, tab_regime, tab_data = st.tabs(
    [
        "🎯 Trader Agent Desk",
        "📊 Model Comparison & Forecast",
        "🌩️ Volatility & Regime Diagnostics",
        "🛰️ Multi-Source Data & Features",
    ]
)

with tab_trader:
    origins = sorted(signals_df["origin_ts"].tolist())
    selected_origin = st.select_slider(
        "Select Day-Ahead Forecast Origin (23:00 D-1 -> Forecasts Next 24h DAM)",
        options=origins,
        value=origins[-1],
    )

    sig_row = signals_df[signals_df["origin_ts"] == selected_origin].iloc[0]
    sig_type = sig_row["signal"]
    css_cls = (
        "bullish"
        if "RISE" in sig_type
        else "bearish"
        if "FALL" in sig_type
        else "caution"
        if "UNCERTAINTY" in sig_type
        else "neutral"
    )

    st.markdown(
        f"""
        <div class="signal-card {css_cls}">
            <h3 style="margin-top:0;">{sig_type.replace('_', ' ')} &nbsp;|&nbsp; Confidence: {sig_row['confidence_level']} ({sig_row['confidence_score']}/100)</h3>
            <p style="font-size:1.05rem; margin-bottom:0.5rem;"><strong>Action Brief:</strong> {sig_row['action_summary']}</p>
            <p style="margin-bottom:0.25rem;"><strong>Target Window:</strong> {sig_row['target_window']} &nbsp;|&nbsp; <strong>Watchlist:</strong> <code>{sig_row['watchlist_status']}</code></p>
            <p style="margin-bottom:0;"><strong>Model Consensus:</strong> {sig_row['model_consensus']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recent 24h Avg MCP", f"₹{sig_row['recent_24h_mcp']:.2f}/kWh")
    c2.metric(
        "Predicted 24h Avg MCP",
        f"₹{sig_row['predicted_mean_mcp']:.2f}/kWh",
        f"{sig_row['expected_change_pct']:+.2f}%",
    )
    c3.metric(
        "Predicted Intraday Range",
        f"₹{sig_row['predicted_trough_mcp']:.2f} – ₹{sig_row['predicted_peak_mcp']:.2f}",
    )
    c4.metric("Mean P90–P10 Uncertainty", f"₹{sig_row['uncertainty_band_rs']:.2f}/kWh")

    st.subheader("Key Exogenous & Market Drivers")
    for drv in str(sig_row["key_drivers"]).split(" | "):
        st.write(f"- {drv}")

    win = preds_df[preds_df["origin_ts"] == pd.Timestamp(selected_origin)].sort_values("horizon_h")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(win["timestamp"]) + list(win["timestamp"])[::-1],
            y=list(win["q90"]) + list(win["q10"])[::-1],
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="P10–P90 Uncertainty Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=win["timestamp"],
            y=win["y_true"],
            mode="lines+markers",
            name="Actual IEX DAM MCP",
            line=dict(color="#111827", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=win["timestamp"],
            y=win["ensemble_pred"],
            mode="lines+markers",
            name="Ensemble Forecast",
            line=dict(color="#2563eb", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=win["timestamp"],
            y=win["lightgbm_pred"],
            mode="lines",
            name="LightGBM",
            line=dict(color="#10b981", dash="dot"),
        )
    )
    if "timesfm_pred" in win.columns:
        fig.add_trace(
            go.Scatter(
                x=win["timestamp"],
                y=win["timesfm_pred"],
                mode="lines",
                name="TimesFM 2.5",
                line=dict(color="#f59e0b", dash="dash"),
            )
        )
    if "kronos_pred" in win.columns:
        fig.add_trace(
            go.Scatter(
                x=win["timestamp"],
                y=win["kronos_pred"],
                mode="lines",
                name="Kronos K-line",
                line=dict(color="#8b5cf6", dash="dashdot"),
            )
        )
    fig.update_layout(
        title=f"Next-24h Hourly Forecast Curve from {selected_origin}",
        xaxis_title="Delivery Hour (IST)",
        yaxis_title="MCP (₹/kWh)",
        height=440,
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Simulated 1 MWh Storage / Load-Shifting Cumulative PnL (Out-of-Sample)")
    bess_sorted = bess_df.sort_values("origin_ts").copy()
    bess_sorted["agent_cum_pnl"] = bess_sorted["agent_pnl_rs"].cumsum()
    bess_sorted["naive_cum_pnl"] = bess_sorted["naive_pnl_rs"].cumsum()
    fig_pnl = go.Figure()
    fig_pnl.add_trace(
        go.Scatter(
            x=bess_sorted["origin_ts"],
            y=bess_sorted["agent_cum_pnl"],
            name="Trader Agent Strategy",
            line=dict(color="#10b981", width=3),
        )
    )
    fig_pnl.add_trace(
        go.Scatter(
            x=bess_sorted["origin_ts"],
            y=bess_sorted["naive_cum_pnl"],
            name="Naive Fixed Schedule",
            line=dict(color="#6b7280", dash="dash"),
        )
    )
    fig_pnl.update_layout(xaxis_title="Test Date", yaxis_title="Cumulative PnL (₹)", height=340)
    st.plotly_chart(fig_pnl, width="stretch")

with tab_bench:
    st.subheader("Time-Aware Out-of-Sample Benchmark (May–Sep 2025)")
    bench_tbl = pd.DataFrame(overall).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(bench_tbl.style.format({
        "mae": "{:.4f}",
        "rmse": "{:.4f}",
        "mape_pct": "{:.2f}%",
        "smape_pct": "{:.2f}%",
        "directional_acc_step_pct": "{:.2f}%",
        "directional_acc_vs_24h_pct": "{:.2f}%",
    }), width="stretch")

    c_l, c_r = st.columns(2)
    with c_l:
        fig_bar = go.Figure(
            data=[
                go.Bar(name="MAE (₹/kWh)", x=bench_tbl["Model"], y=bench_tbl["mae"]),
                go.Bar(name="RMSE (₹/kWh)", x=bench_tbl["Model"], y=bench_tbl["rmse"]),
            ]
        )
        fig_bar.update_layout(barmode="group", title="Error Comparison (Lower is Better)", height=360)
        st.plotly_chart(fig_bar, width="stretch")
    with c_r:
        fig_imp = go.Figure(
            go.Bar(
                x=imp_df.head(15)["importance_gain"][::-1],
                y=imp_df.head(15)["feature"][::-1],
                orientation="h",
                marker_color="#2563eb",
            )
        )
        fig_imp.update_layout(title="Top 15 LightGBM Gain Feature Importances", height=360)
        st.plotly_chart(fig_imp, width="stretch")

with tab_regime:
    st.subheader("Performance Across Market Regimes, Hours, and Seasons")
    col_a, col_b = st.columns(2)
    vol_df = pd.read_csv(REPORTS_DIR / "eval_by_volatility.csv")
    season_df = pd.read_csv(REPORTS_DIR / "eval_by_season.csv")
    day_df = pd.read_csv(REPORTS_DIR / "eval_by_day_type.csv")
    hour_df = pd.read_csv(REPORTS_DIR / "eval_by_hour.csv")

    with col_a:
        st.markdown("**High-Volatility Spikes vs Normal Regime (MAE)**")
        st.dataframe(vol_df.pivot(index="model", columns="volatility_regime", values="mae").round(3), width="stretch")
        st.markdown("**Weekday vs Weekend/Holiday (MAE)**")
        st.dataframe(day_df.pivot(index="model", columns="day_type", values="mae").round(3), width="stretch")
    with col_b:
        st.markdown("**Seasonal Stability (MAE)**")
        st.dataframe(season_df.pivot(index="model", columns="season", values="mae").round(3), width="stretch")

    fig_hr = go.Figure()
    for m_name, grp in hour_df.groupby("model"):
        fig_hr.add_trace(go.Scatter(x=grp["hour"], y=grp["mae"], mode="lines+markers", name=m_name))
    fig_hr.update_layout(
        title="MAE by Delivery Hour of Day (IST) — Solar Midday vs Evening Peak",
        xaxis_title="Hour of Day (0–23)",
        yaxis_title="MAE (₹/kWh)",
        height=380,
    )
    st.plotly_chart(fig_hr, width="stretch")

with tab_data:
    st.subheader("Synchronized Multi-Source Dataset Explorer")
    sample_tail = feat_df.tail(24 * 30)
    fig_exo = go.Figure()
    fig_exo.add_trace(go.Scatter(x=sample_tail["timestamp"], y=sample_tail["mcp_mean"], name="DAM MCP (₹/kWh)"))
    fig_exo.add_trace(go.Scatter(x=sample_tail["timestamp"], y=sample_tail["nat_temperature_2m"] / 5.0, name="National Temp / 5 (°C)"))
    fig_exo.add_trace(go.Scatter(x=sample_tail["timestamp"], y=sample_tail["demand_gw"], name="IEX Demand (GW)"))
    fig_exo.update_layout(title="Last 30 Days: MCP vs Grid Demand & Scaled National Temperature", height=360)
    st.plotly_chart(fig_exo, width="stretch")

    headlines_path = RAW_DATA_DIR / "news_headlines_log.parquet"
    if headlines_path.exists():
        news_log = pd.read_parquet(headlines_path).sort_values("pub_dt", ascending=False)
        st.markdown("**Recent Scored Indian Power & IEX News Headlines (VADER + Energy Lexicon)**")
        st.dataframe(
            news_log[["pub_dt", "title", "vader_sentiment", "domain_pressure", "topic_intensity"]].head(20),
            width="stretch",
        )
