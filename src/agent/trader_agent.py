"""Trader Agent: converts multi-model IEX price forecasts into structured trading insights."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TraderSignal:
    """Structured decision-support output for an IEX electricity trader or DISCOM desk."""

    origin_ts: str
    target_window: str
    signal: str  # PRICE_LIKELY_TO_RISE | PRICE_LIKELY_TO_FALL | NO_STRONG_SIGNAL | HIGH_UNCERTAINTY_CAUTION
    watchlist_status: str  # ACTIONABLE_ALERT | MONITOR_CLOSELY | HOLD_WAIT_FOR_DATA | RISK_CAUTION
    confidence_level: str  # HIGH | MEDIUM | LOW
    confidence_score: float  # 0..100
    recent_24h_mcp: float
    predicted_mean_mcp: float
    predicted_peak_mcp: float
    predicted_trough_mcp: float
    expected_change_rs: float
    expected_change_pct: float
    uncertainty_band_rs: float
    model_consensus: str
    key_drivers: list[str]
    action_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IEXTraderAgent:
    """Grounded decision-support agent sitting atop Kronos, TimesFM, and LightGBM forecasts.

    Rather than replacing trader judgment, the agent synthesizes:
    1. Expected price delta vs recent 24h market clearing level.
    2. Cross-model directional agreement (LightGBM vs TimesFM vs Kronos).
    3. Forecast uncertainty width (P90 - P10 interval).
    4. Exogenous confirmation from weather anomalies, grid reserve margin, and news sentiment.
    """

    def __init__(
        self,
        rise_threshold_pct: float = 4.0,
        fall_threshold_pct: float = -4.0,
        high_uncertainty_ratio: float = 0.65,
    ):
        self.rise_threshold_pct = rise_threshold_pct
        self.fall_threshold_pct = fall_threshold_pct
        self.high_uncertainty_ratio = high_uncertainty_ratio

    def evaluate_window(
        self,
        origin_ts: pd.Timestamp,
        model_forecasts: dict[str, pd.DataFrame],
        context_row: pd.Series,
        weights: dict[str, float] | None = None,
    ) -> TraderSignal:
        """Generate a structured trader recommendation for the next 24h window."""
        if not model_forecasts:
            raise ValueError("At least one model forecast DataFrame is required.")

        default_weights = {"LightGBM": 0.50, "TimesFM": 0.30, "Kronos": 0.20}
        active_weights = {
            name: (weights or default_weights).get(name, 1.0)
            for name in model_forecasts
        }
        w_sum = sum(active_weights.values()) or 1.0
        active_weights = {k: v / w_sum for k, v in active_weights.items()}

        recent_24h_mcp = float(context_row.get("mcp_roll_mean_24h", context_row.get("mcp_mean", 4.0)))
        recent_24h_mcp = max(recent_24h_mcp, 0.1)

        per_model_mean = {}
        ensemble_series = None
        q10_series = None
        q90_series = None

        for m_name, m_df in model_forecasts.items():
            w = active_weights[m_name]
            yp = m_df["y_pred"].values.astype(float)
            per_model_mean[m_name] = float(np.mean(yp))
            ensemble_series = yp * w if ensemble_series is None else ensemble_series + yp * w

            q10_v = m_df["q10"].values.astype(float) if "q10" in m_df else yp * 0.85
            q90_v = m_df["q90"].values.astype(float) if "q90" in m_df else yp * 1.15
            q10_series = q10_v * w if q10_series is None else q10_series + q10_v * w
            q90_series = q90_v * w if q90_series is None else q90_series + q90_v * w

        pred_mean = float(np.mean(ensemble_series))
        pred_peak = float(np.max(ensemble_series))
        pred_trough = float(np.min(ensemble_series))
        expected_change_rs = pred_mean - recent_24h_mcp
        expected_change_pct = (expected_change_rs / recent_24h_mcp) * 100.0
        uncertainty_band = float(np.mean(q90_series - q10_series))
        uncertainty_ratio = uncertainty_band / max(pred_mean, 0.5)

        # Cross-model directional votes (weighted over calibrated active models)
        model_deltas = {
            m: val - recent_24h_mcp
            for m, val in per_model_mean.items()
            if active_weights.get(m, 0.0) > 0.0
        }
        if not model_deltas:
            model_deltas = {m: val - recent_24h_mcp for m, val in per_model_mean.items()}
        bull_votes = sum(1 for d in model_deltas.values() if d > recent_24h_mcp * 0.02)
        bear_votes = sum(1 for d in model_deltas.values() if d < -recent_24h_mcp * 0.02)
        n_models = len(model_deltas)
        agreement_ratio = max(bull_votes, bear_votes) / max(n_models, 1)

        # Exogenous corroboration
        temp_anom = float(context_row.get("nat_temp_anomaly_30d", 0.0))
        demand_supply = float(context_row.get("demand_supply_ratio_lag24h", 0.5))
        reserve_gw = float(context_row.get("reserve_margin_gw_lag24h", 10.0))
        news_sent = float(context_row.get("news_sentiment_lag24h", 0.0))
        news_press = float(context_row.get("news_price_pressure_lag24h", 0.0))

        drivers: list[str] = []
        exo_support = 0.0

        if abs(temp_anom) >= 1.2:
            direction_txt = "above" if temp_anom > 0 else "below"
            drivers.append(f"National temp {abs(temp_anom):.1f}°C {direction_txt} 30-day norm")
            if (expected_change_pct > 0 and temp_anom > 0) or (expected_change_pct < 0 and temp_anom < 0):
                exo_support += 10.0

        if demand_supply >= 0.45 or reserve_gw <= 8.0:
            drivers.append(
                f"Tight grid balance: Demand/Supply ratio {demand_supply:.2f} (reserve {reserve_gw:.1f} GW)"
            )
            if expected_change_pct > 0:
                exo_support += 10.0
        elif demand_supply <= 0.25:
            drivers.append(f"Ample supply surplus: reserve margin {reserve_gw:.1f} GW")
            if expected_change_pct < 0:
                exo_support += 8.0

        if abs(news_press) >= 0.15 or abs(news_sent) >= 0.25:
            drivers.append(
                f"News signal: pressure {news_press:+.2f}, VADER sentiment {news_sent:+.2f}"
            )
            if (expected_change_pct > 0 and news_press > 0) or (expected_change_pct < 0 and news_press < 0):
                exo_support += 7.0

        peak_hour = int(np.argmax(ensemble_series))
        trough_hour = int(np.argmin(ensemble_series))
        drivers.append(
            f"Intraday spread: trough Rs.{pred_trough:.2f} (H{trough_hour:02d}) -> peak Rs.{pred_peak:.2f} (H{peak_hour:02d})"
        )

        # Confidence scoring (0-100)
        magnitude_score = min(abs(expected_change_pct) * 2.5, 35.0)
        agreement_score = agreement_ratio * 35.0
        certainty_penalty = min(uncertainty_ratio * 30.0, 28.0)
        raw_conf = 25.0 + magnitude_score + agreement_score + exo_support - certainty_penalty
        confidence_score = float(np.clip(raw_conf, 10.0, 96.0))

        if confidence_score >= 70.0:
            confidence_level = "HIGH"
        elif confidence_score >= 45.0:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "LOW"

        # Decision gating
        if uncertainty_ratio >= self.high_uncertainty_ratio or (bull_votes > 0 and bear_votes > 0 and abs(expected_change_pct) < 6.0):
            signal = "HIGH_UNCERTAINTY_CAUTION"
            watchlist = "RISK_CAUTION"
        elif expected_change_pct >= self.rise_threshold_pct and bull_votes >= max(1, n_models // 2):
            signal = "PRICE_LIKELY_TO_RISE"
            watchlist = "ACTIONABLE_ALERT" if confidence_level in ("HIGH", "MEDIUM") else "MONITOR_CLOSELY"
        elif expected_change_pct <= self.fall_threshold_pct and bear_votes >= max(1, n_models // 2):
            signal = "PRICE_LIKELY_TO_FALL"
            watchlist = "ACTIONABLE_ALERT" if confidence_level in ("HIGH", "MEDIUM") else "MONITOR_CLOSELY"
        else:
            signal = "NO_STRONG_SIGNAL"
            watchlist = "HOLD_WAIT_FOR_DATA"

        consensus_str = ", ".join(
            f"{m}: Rs.{v:.2f} ({((v - recent_24h_mcp) / recent_24h_mcp) * 100:+.1f}%)"
            for m, v in per_model_mean.items()
        )

        target_start = (origin_ts + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
        target_end = (origin_ts + pd.Timedelta(hours=24)).strftime("%Y-%m-%d %H:%M")

        if signal == "PRICE_LIKELY_TO_RISE":
            action_summary = (
                f"BULLISH DAM BIAS (+{expected_change_pct:.1f}% to Rs.{pred_mean:.2f}/kWh vs Rs.{recent_24h_mcp:.2f} 24h avg). "
                f"Buyers/DISCOMs should front-load procurement near H{trough_hour:02d} trough (Rs.{pred_trough:.2f}); "
                f"generators/BESS target H{peak_hour:02d} peak (Rs.{pred_peak:.2f})."
            )
        elif signal == "PRICE_LIKELY_TO_FALL":
            action_summary = (
                f"BEARISH DAM BIAS ({expected_change_pct:.1f}% to Rs.{pred_mean:.2f}/kWh vs Rs.{recent_24h_mcp:.2f} 24h avg). "
                f"Hold discretionary spot purchases for softer clearing windows; lock bilateral/DAM sells early before price softens."
            )
        elif signal == "HIGH_UNCERTAINTY_CAUTION":
            action_summary = (
                f"HIGH UNCERTAINTY (P90-P10 band Rs.{uncertainty_band:.2f}/kWh; model spread {consensus_str}). "
                f"Avoid aggressive directional bids on forecast alone; tighten risk limits and monitor RTM."
            )
        else:
            action_summary = (
                f"RANGE-BOUND / NEUTRAL ({expected_change_pct:+.1f}% around Rs.{pred_mean:.2f}/kWh). "
                f"Maintain baseline DAM bid curve and exploit only intraday peak-trough spread (Rs.{pred_peak - pred_trough:.2f}/kWh)."
            )

        return TraderSignal(
            origin_ts=origin_ts.strftime("%Y-%m-%d %H:%M"),
            target_window=f"{target_start} -> {target_end}",
            signal=signal,
            watchlist_status=watchlist,
            confidence_level=confidence_level,
            confidence_score=round(confidence_score, 1),
            recent_24h_mcp=round(recent_24h_mcp, 3),
            predicted_mean_mcp=round(pred_mean, 3),
            predicted_peak_mcp=round(pred_peak, 3),
            predicted_trough_mcp=round(pred_trough, 3),
            expected_change_rs=round(expected_change_rs, 3),
            expected_change_pct=round(expected_change_pct, 2),
            uncertainty_band_rs=round(uncertainty_band, 3),
            model_consensus=consensus_str,
            key_drivers=drivers,
            action_summary=action_summary,
        )


def simulate_bess_arbitrage_backtest(
    eval_df: pd.DataFrame,
    pred_col: str = "ensemble_pred",
    round_trip_efficiency: float = 0.88,
    min_spread_rs: float = 1.0,
) -> dict[str, Any]:
    """Simulate a 1 MWh Battery Storage / Procurement Shifting desk over unseen test days.

    Each day (24h origin), the Trader Agent schedules charging/buying in the lowest
    predicted 4 hours and discharging/selling in the highest predicted 4 hours ONLY if
    the predicted spread clears `min_spread_rs` (avoiding noisy low-conviction trades).
    Evaluated against actual realized IEX DAM MCP!
    """
    daily_rows = []
    for origin_ts, grp in eval_df.groupby("origin_ts"):
        if len(grp) < 24:
            continue
        grp = grp.sort_values("horizon_h")
        pred = grp[pred_col].values
        actual = grp["y_true"].values

        pred_low_idx = np.argsort(pred)[:4]
        pred_high_idx = np.argsort(pred)[-4:]
        pred_spread = float(np.mean(pred[pred_high_idx]) - np.mean(pred[pred_low_idx]))

        if pred_spread >= min_spread_rs:
            # 1 MWh/h for 4h -> 4000 kWh shifted; Rs/kWh * 1000 = Rs/MWh
            charge_cost_rs_mwh = float(np.sum(actual[pred_low_idx]) * 1000.0)
            discharge_rev_rs_mwh = float(np.sum(actual[pred_high_idx]) * 1000.0 * round_trip_efficiency)
            pnl_rs = discharge_rev_rs_mwh - charge_cost_rs_mwh
            traded = True
        else:
            pnl_rs = 0.0
            traded = False

        # Naive benchmark: always buy hours 0-3, sell hours 18-21
        naive_cost = float(np.sum(actual[:4]) * 1000.0)
        naive_rev = float(np.sum(actual[18:22]) * 1000.0 * round_trip_efficiency)
        naive_pnl = naive_rev - naive_cost

        daily_rows.append(
            {
                "origin_ts": origin_ts,
                "traded": traded,
                "pred_spread_rs_kwh": pred_spread,
                "agent_pnl_rs": pnl_rs,
                "naive_pnl_rs": naive_pnl,
            }
        )

    res_df = pd.DataFrame(daily_rows)
    traded_df = res_df[res_df["traded"]]
    return {
        "daily_pnl": res_df,
        "total_days": int(len(res_df)),
        "active_trade_days": int(len(traded_df)),
        "total_agent_pnl_rs": float(res_df["agent_pnl_rs"].sum()),
        "total_naive_pnl_rs": float(res_df["naive_pnl_rs"].sum()),
        "win_rate_pct": float((traded_df["agent_pnl_rs"] > 0).mean() * 100.0) if len(traded_df) else 0.0,
        "avg_daily_pnl_rs": float(traded_df["agent_pnl_rs"].mean()) if len(traded_df) else 0.0,
    }
