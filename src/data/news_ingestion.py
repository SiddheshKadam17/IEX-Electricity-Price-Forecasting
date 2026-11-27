"""Indian power & IEX market news signal ingestion and VADER/domain scoring."""

from __future__ import annotations

import email.utils
import logging
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import NEWS_RAW_PATH

logger = logging.getLogger(__name__)

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"

# Domain-specific energy market pressure lexicons
BULLISH_PRICE_TERMS = {
    "shortage",
    "deficit",
    "heatwave",
    "heat wave",
    "peak demand",
    "record demand",
    "outage",
    "coal crunch",
    "congestion",
    "surge",
    "spike",
    "scarcity",
    "blackout",
    "low hydro",
    "thermal",
}
BEARISH_PRICE_TERMS = {
    "surplus",
    "monsoon",
    "excess supply",
    "solar record",
    "wind surge",
    "price drop",
    "fall in mcp",
    "comfortable coal",
    "glut",
    "renewable boom",
    "softening",
}
MARKET_RELEVANT_TERMS = {
    "iex",
    "indian energy exchange",
    "day-ahead",
    "mcp",
    "cerc",
    "posoco",
    "grid-india",
    "power demand",
    "electricity price",
    "discom",
    "coal",
    "tariff",
}


def _score_headline(title: str, analyzer: SentimentIntensityAnalyzer) -> dict[str, float]:
    """Compute VADER sentiment and domain price-pressure / topic-intensity scores."""
    text = title.lower()
    vader_comp = analyzer.polarity_scores(title)["compound"]

    bull_hits = sum(1 for t in BULLISH_PRICE_TERMS if t in text)
    bear_hits = sum(1 for t in BEARISH_PRICE_TERMS if t in text)
    rel_hits = sum(1 for t in MARKET_RELEVANT_TERMS if t in text)

    # Price-pressure polarity: +1 = upward price pressure, -1 = downward pressure
    domain_pressure = float(np.clip((bull_hits - bear_hits) * 0.35, -1.0, 1.0))
    topic_intensity = float(np.clip((bull_hits + bear_hits + rel_hits) / 4.0, 0.0, 1.0))
    is_relevant = 1.0 if (rel_hits > 0 or bull_hits > 0 or bear_hits > 0) else 0.0

    return {
        "vader_sentiment": float(vader_comp),
        "domain_pressure": domain_pressure,
        "topic_intensity": topic_intensity,
        "is_relevant": is_relevant,
    }


def _fetch_month_headlines(month_start: pd.Timestamp, month_end: pd.Timestamp) -> list[dict]:
    """Fetch India power/IEX headlines for a single calendar month from Google News RSS."""
    after_str = month_start.strftime("%Y-%m-%d")
    before_str = (month_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    query = (
        f'("Indian Energy Exchange" OR "India power demand" OR "electricity price India" '
        f'OR "coal shortage power India") after:{after_str} before:{before_str}'
    )
    params = {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    resp = requests.get(GOOGLE_NEWS_RSS, params=params, timeout=20)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    rows = []
    for item in root.findall(".//item"):
        title = item.findtext("title") or ""
        pub_raw = item.findtext("pubDate") or ""
        try:
            pub_dt = pd.Timestamp(email.utils.parsedate_to_datetime(pub_raw)).tz_convert("Asia/Kolkata").tz_localize(None)
        except Exception:
            continue
        rows.append({"pub_dt": pub_dt, "title": title})
    return rows


def fetch_news_signals_hourly(
    start_date: str = "2023-01-01",
    end_date: str = "2025-10-01",
    cache_path: Path = NEWS_RAW_PATH,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Collect historical India power/IEX news signals and align to hourly IST grid.

    Uses monthly date-bounded Google News RSS queries scored by VADER + energy
    market keyword intensity, aggregated causally with trailing 24h/72h windows
    so future headlines never leak into earlier hours.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force_refresh:
        cached = pd.read_parquet(cache_path)
        if len(cached) > 0:
            logger.info("Using cached news signals parquet at %s", cache_path)
            return cached

    analyzer = SentimentIntensityAnalyzer()
    months = pd.date_range(start_date, end_date, freq="MS")
    all_articles: list[dict] = []

    for m_start in months:
        m_end = min(m_start + pd.offsets.MonthEnd(1), pd.Timestamp(end_date))
        try:
            items = _fetch_month_headlines(m_start, m_end)
            all_articles.extend(items)
        except Exception as exc:
            logger.warning("RSS fetch warning for %s: %s", m_start.strftime("%Y-%m"), exc)
        time.sleep(0.25)

    full_idx = pd.date_range(f"{start_date} 00:00:00", f"{end_date} 23:00:00", freq="1h")
    hourly_base = pd.DataFrame(index=full_idx)
    hourly_base.index.name = "timestamp"

    if all_articles:
        art_df = pd.DataFrame(all_articles).drop_duplicates(subset=["title"])
        scores = art_df["title"].apply(lambda t: _score_headline(t, analyzer)).apply(pd.Series)
        art_df = pd.concat([art_df, scores], axis=1)
        art_df["hour_ts"] = art_df["pub_dt"].dt.floor("1h")
        art_df = art_df[
            (art_df["hour_ts"] >= full_idx.min()) & (art_df["hour_ts"] <= full_idx.max())
        ]

        # Save raw headline log alongside hourly features for dashboard inspection
        headlines_path = cache_path.parent / "news_headlines_log.parquet"
        art_df.sort_values("pub_dt").to_parquet(headlines_path, index=False)

        agg = art_df.groupby("hour_ts").agg(
            raw_event_count=("title", "count"),
            raw_sentiment=("vader_sentiment", "mean"),
            raw_pressure=("domain_pressure", "mean"),
            raw_topic_intensity=("topic_intensity", "mean"),
            raw_relevant_count=("is_relevant", "sum"),
        )
        hourly_base = hourly_base.join(agg, how="left")
    else:
        for col in [
            "raw_event_count",
            "raw_sentiment",
            "raw_pressure",
            "raw_topic_intensity",
            "raw_relevant_count",
        ]:
            hourly_base[col] = np.nan

    hourly_base["raw_event_count"] = hourly_base["raw_event_count"].fillna(0.0)
    hourly_base["raw_relevant_count"] = hourly_base["raw_relevant_count"].fillna(0.0)

    # Causal rolling signals (strictly backward-looking 72h & 7d news memory)
    hourly_base["news_event_count_72h"] = hourly_base["raw_event_count"].rolling(72, min_periods=1).sum()
    hourly_base["news_relevant_freq_7d"] = (
        hourly_base["raw_relevant_count"].rolling(168, min_periods=1).sum() / 7.0
    )
    hourly_base["news_sentiment"] = (
        hourly_base["raw_sentiment"].ffill(limit=168).fillna(0.0)
    )
    hourly_base["news_price_pressure"] = (
        hourly_base["raw_pressure"].ffill(limit=168).fillna(0.0)
    )
    hourly_base["news_topic_intensity"] = (
        hourly_base["raw_topic_intensity"].ffill(limit=168).fillna(0.0)
    )

    out = hourly_base[
        [
            "news_sentiment",
            "news_price_pressure",
            "news_event_count_72h",
            "news_topic_intensity",
            "news_relevant_freq_7d",
        ]
    ].reset_index()
    out.to_parquet(cache_path, index=False)
    return out
