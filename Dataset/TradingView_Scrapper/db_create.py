"""
Ripple Dataset Generator (Daily) - Version 1

Creates:
1) events table: one row per news event for a primary ticker
2) event_targets table: multiple rows per event (self + competitors + sector ETF + SPY + optional proxy ETF),
   with abnormal returns for ripple analysis.

Run:
  python ripple_dataset.py --start 2023-01-01 --end 2024-12-31 --k_competitors 5 --threshold 0.02

Optional NewsAPI:
  export NEWSAPI_KEY="YOUR_KEY"
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from dataclasses import dataclass
from datetime import datetime, time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# yfinance is commonly used for prototyping
import yfinance as yf

try:
    from zoneinfo import ZoneInfo  # py>=3.9
except Exception:
    from pytz import timezone as ZoneInfo  # type: ignore

try:
    import requests
except ImportError:
    requests = None  # NewsAPI will be disabled unless requests installed


NY_TZ = ZoneInfo("America/New_York")


# ---------------------------
# Config
# ---------------------------

DEFAULT_UNIVERSE_30 = [
    # Large-cap tech + adjacent (edit freely)
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "ORCL", "IBM", "INTC",
    "AMD", "QCOM", "AVGO", "ADBE", "CRM", "CSCO", "NFLX", "TSM", "ASML", "TXN",
    "SAP", "UBER", "SHOP", "SNOW", "PLTR", "NOW", "INTU", "PYPL", "ARM", "DELL"
]

SECTOR_ETF_BY_SECTOR = {
    # Classic SPDR sector ETFs
    "Technology": "XLK",
    "Consumer Discretionary": "XLY",
    "Communication Services": "XLC",
    "Financial Services": "XLF",
    "Financial": "XLF",
    "Energy": "XLE",
    "Healthcare": "XLV",
    "Industrials": "XLI",
    "Basic Materials": "XLB",
    "Materials": "XLB",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Consumer Staples": "XLP",
}

# Optional ecosystem proxy ETF by “theme”.
# This is intentionally simple; you can expand.
PROXY_ETF_BY_SECTOR = {
    "Technology": "SOXX",                  # semis proxy
    "Communication Services": "XLC",        # already sector-ish
    "Consumer Discretionary": "XLY",
    "Financial Services": "XLF",
    "Energy": "XLE",
    "Healthcare": "XLV",
    "Industrials": "XLI",
}


@dataclass
class PipelineConfig:
    tickers: List[str]
    start: str
    end: str
    k_competitors: int = 5
    big_move_threshold: float = 0.02
    outputs_dir: str = "outputs"
    data_dir: str = "data"
    sample_news_filename: str = "sample_news.csv"
    market_proxy: str = "SPY"
    # labeling rule: after 16:00 NY time => t0 is next trading day close
    market_close_time: time = time(16, 0)
    min_corr_abs: float = 0.15  # filter out weak "competitors" if needed


# ---------------------------
# Logging
# ---------------------------

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


# ---------------------------
# Helpers
# ---------------------------

def sha1_12(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_datetime_utc(x: str | datetime) -> pd.Timestamp:
    ts = pd.to_datetime(x, utc=True, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Cannot parse datetime: {x}")
    return ts


def utc_to_ny(ts_utc: pd.Timestamp) -> pd.Timestamp:
    # Ensure tz-aware UTC then convert
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    return ts_utc.tz_convert(NY_TZ)


# ---------------------------
# Prices
# ---------------------------

def fetch_daily_prices(all_tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Fetch daily prices via yfinance. Returns a long dataframe:
    [date, ticker, open, high, low, close, volume]
    """
    logging.info(f"Fetching daily prices for {len(all_tickers)} tickers via yfinance...")
    # yfinance end is inclusive-ish but behaves like pandas: safer to include end+1 by leaving as given
    data = yf.download(
        tickers=all_tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    if data is None or data.empty:
        raise RuntimeError("No price data returned from yfinance.")

    # yfinance returns either single-index columns (if 1 ticker) or multiindex
    rows = []
    if isinstance(data.columns, pd.MultiIndex):
        for t in all_tickers:
            if t not in data.columns.get_level_values(0):
                continue
            df_t = data[t].copy()
            df_t["ticker"] = t
            df_t = df_t.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
            df_t["date"] = pd.to_datetime(df_t.index).date
            rows.append(df_t[["date", "ticker", "open", "high", "low", "close", "volume"]])
        prices = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    else:
        # single ticker case
        t = all_tickers[0]
        df_t = data.copy()
        df_t["ticker"] = t
        df_t = df_t.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
        df_t["date"] = pd.to_datetime(df_t.index).date
        prices = df_t[["date", "ticker", "open", "high", "low", "close", "volume"]].reset_index(drop=True)

    prices = prices.dropna(subset=["close"]).copy()
    prices["date"] = pd.to_datetime(prices["date"])
    return prices


def pivot_close(prices: pd.DataFrame) -> pd.DataFrame:
    """Pivot close prices into [date x ticker] dataframe."""
    wide = prices.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
    return wide


def compute_daily_returns(close_wide: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily returns."""
    rets = close_wide.pct_change().replace([np.inf, -np.inf], np.nan)
    return rets


# ---------------------------
# Fundamentals / metadata (sector)
# ---------------------------

def fetch_sector_map(tickers: List[str]) -> Dict[str, Optional[str]]:
    """
    Fetch sector classification from yfinance 'info' (can be slow/spotty).
    We keep it best-effort; if missing, sector will be None.
    """
    sector_map: Dict[str, Optional[str]] = {}
    logging.info("Fetching sector classification (best-effort) via yfinance Ticker.info...")
    for t in tickers:
        try:
            info = yf.Ticker(t).info
            sector = info.get("sector")
            sector_map[t] = sector
        except Exception:
            sector_map[t] = None
    return sector_map


def sector_to_etf(sector: Optional[str]) -> Optional[str]:
    if not sector:
        return None
    return SECTOR_ETF_BY_SECTOR.get(sector)


def sector_to_proxy_etf(sector: Optional[str]) -> Optional[str]:
    if not sector:
        return None
    return PROXY_ETF_BY_SECTOR.get(sector)


# ---------------------------
# Competitors (dynamic via correlation)
# ---------------------------

def build_competitor_map(
    tickers: List[str],
    returns_wide: pd.DataFrame,
    k: int,
    min_corr_abs: float = 0.0,
) -> Dict[str, List[str]]:
    """
    Competitors = top-k correlated tickers by absolute correlation (excluding self).
    Uses daily returns across the available date range.

    For stronger rigor you can:
      - use rolling window and only past data per event (later).
    """
    logging.info("Building dynamic competitor map via correlation...")
    corr = returns_wide[tickers].corr(min_periods=40)  # require at least ~2 months
    comp_map: Dict[str, List[str]] = {}
    for t in tickers:
        if t not in corr.columns:
            comp_map[t] = []
            continue
        series = corr[t].drop(labels=[t], errors="ignore").dropna()
        series = series.reindex(series.abs().sort_values(ascending=False).index)
        if min_corr_abs > 0:
            series = series[series.abs() >= min_corr_abs]
        comps = series.head(k).index.tolist()
        comp_map[t] = comps
    return comp_map


# ---------------------------
# News
# ---------------------------

def load_sample_news(data_dir: str, filename: str) -> pd.DataFrame:
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Sample news file not found at {path}. Create it or enable NewsAPI."
        )
    df = pd.read_csv(path)
    required = {"ticker", "published_at_utc", "headline", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"sample_news.csv missing columns: {missing}")
    return df


def fetch_news_newsapi(
    tickers: List[str],
    start: str,
    end: str,
    api_key: str,
    page_size: int = 100,
    max_pages: int = 2,
) -> pd.DataFrame:
    """
    Fetch news from NewsAPI (https://newsapi.org/).
    Notes:
      - NewsAPI 'everything' supports q + from/to dates.
      - Rate limits apply.
    """
    if requests is None:
        raise ImportError("requests not installed; cannot call NewsAPI. Install requests or use sample news.")
    base_url = "https://newsapi.org/v2/everything"
    rows = []
    start_dt = pd.to_datetime(start).date()
    end_dt = pd.to_datetime(end).date()

    logging.info("Fetching news via NewsAPI (best-effort, limited pages)...")
    for t in tickers:
        # Query pattern: include ticker token; you can improve with company names later
        q = f'"{t}" OR {t}'
        params = {
            "q": q,
            "from": str(start_dt),
            "to": str(end_dt),
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": page_size,
            "apiKey": api_key,
            "page": 1,
        }
        for page in range(1, max_pages + 1):
            params["page"] = page
            try:
                resp = requests.get(base_url, params=params, timeout=20)
                resp.raise_for_status()
                payload = resp.json()
                articles = payload.get("articles", [])
                for a in articles:
                    published = a.get("publishedAt")
                    title = a.get("title") or ""
                    source = (a.get("source") or {}).get("name") or "unknown"
                    if not published or not title.strip():
                        continue
                    rows.append(
                        {
                            "ticker": t,
                            "published_at_utc": published,
                            "headline": title.strip(),
                            "source": source,
                        }
                    )
            except Exception as e:
                logging.warning(f"NewsAPI failed for {t} page {page}: {e}")
                break

    df = pd.DataFrame(rows)
    return df


def standardize_news(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["published_at_utc"] = df["published_at_utc"].apply(to_datetime_utc)
    df["headline"] = df["headline"].astype(str).str.strip()
    df["source"] = df["source"].astype(str).fillna("unknown")

    df["published_date_utc"] = df["published_at_utc"].dt.date.astype(str)
    df["news_id"] = df.apply(
        lambda r: sha1_12(f"{r['ticker']}|{r['published_at_utc'].isoformat()}|{r['headline']}"),
        axis=1,
    )

    # dedupe exact headlines per ticker per day
    df["dedupe_key"] = df["ticker"].astype(str) + "|" + df["published_date_utc"].astype(str) + "|" + df["headline"].astype(str)
    df = df.drop_duplicates(subset=["dedupe_key"]).drop(columns=["dedupe_key"])
    return df[["news_id", "ticker", "published_at_utc", "headline", "source"]].sort_values(["ticker", "published_at_utc"])


def fetch_news(cfg: PipelineConfig) -> pd.DataFrame:
    api_key = os.environ.get("NEWSAPI_KEY", "").strip()
    df = pd.DataFrame()
    api_key = "c8832cc71a5e424bb805a4242e5104af"
    if api_key:
        try:
            df = fetch_news_newsapi(cfg.tickers, cfg.start, cfg.end, api_key=api_key)
        except Exception as e:
            logging.warning(f"NewsAPI mode failed, falling back to sample news. Error: {e}")

    if df is None or df.empty:
        logging.info("Using offline sample news dataset.")
        df = load_sample_news(cfg.data_dir, cfg.sample_news_filename)

    df_std = standardize_news(df)
    # keep only universe tickers
    df_std = df_std[df_std["ticker"].isin(cfg.tickers)].copy()
    return df_std


# ---------------------------
# Trading calendar alignment
# ---------------------------

def build_trading_days(prices: pd.DataFrame, market_ticker: str) -> List[pd.Timestamp]:
    spy_days = (
        prices.loc[prices["ticker"] == market_ticker, "date"]
        .dropna()
        .sort_values()
        .unique()
        .tolist()
    )
    if not spy_days:
        raise RuntimeError(f"No trading days found for {market_ticker}.")
    return [pd.Timestamp(d).normalize() for d in spy_days]


def next_trading_day(trading_days: List[pd.Timestamp], d: pd.Timestamp) -> Optional[pd.Timestamp]:
    # find first trading day >= d
    for td in trading_days:
        if td >= d:
            return td
    return None


def trading_day_after(trading_days: List[pd.Timestamp], d: pd.Timestamp) -> Optional[pd.Timestamp]:
    # find d and return next
    for i, td in enumerate(trading_days):
        if td == d:
            if i + 1 < len(trading_days):
                return trading_days[i + 1]
            return None
    # if d not exactly in list, find next day then after it
    nd = next_trading_day(trading_days, d)
    if nd is None:
        return None
    return trading_day_after(trading_days, nd)


def assign_t0_t1(cfg: PipelineConfig, trading_days: List[pd.Timestamp], published_at_utc: pd.Timestamp) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """
    Labeling rule:
      - convert published time to NY
      - if time < 16:00 and published date is a trading day => t0 = same day
      - else t0 = next trading day
      - t1 = trading day immediately after t0
    """
    pub_ny = utc_to_ny(published_at_utc)
    pub_day = pd.Timestamp(pub_ny.date()).normalize()

    is_trading_day = pub_day in set(trading_days)
    before_close = pub_ny.time() < cfg.market_close_time

    if is_trading_day and before_close:
        t0 = pub_day
    else:
        t0 = next_trading_day(trading_days, pub_day + pd.Timedelta(days=0))
        # If it was a non-trading day, next_trading_day(pub_day) already moves forward.
        # If it was after close on a trading day, we want the next trading day:
        if is_trading_day and not before_close:
            t0 = trading_day_after(trading_days, pub_day)

    if t0 is None:
        return None, None
    t1 = trading_day_after(trading_days, t0)
    return t0, t1


# ---------------------------
# Ripple expansion and labeling
# ---------------------------

def expand_targets_for_event(
    primary: str,
    competitor_map: Dict[str, List[str]],
    sector_map: Dict[str, Optional[str]],
    cfg: PipelineConfig,
) -> List[Tuple[str, str]]:
    """
    Returns list of (target_ticker, relation_type).
    relation_type in {self, competitor, sector_etf, proxy_etf, market}
    """
    targets: List[Tuple[str, str]] = []
    targets.append((primary, "self"))

    for c in competitor_map.get(primary, []):
        targets.append((c, "competitor"))

    sector = sector_map.get(primary)
    sector_etf = sector_to_etf(sector)
    if sector_etf:
        targets.append((sector_etf, "sector_etf"))

    proxy_etf = sector_to_proxy_etf(sector)
    if proxy_etf and proxy_etf != sector_etf:
        targets.append((proxy_etf, "proxy_etf"))

    targets.append((cfg.market_proxy, "market"))
    # dedupe while preserving order
    seen = set()
    uniq: List[Tuple[str, str]] = []
    for t, r in targets:
        if t not in seen:
            seen.add(t)
            uniq.append((t, r))
    return uniq


def label_event_targets(
    events: pd.DataFrame,
    prices_close_wide: pd.DataFrame,
    trading_days: List[pd.Timestamp],
    competitor_map: Dict[str, List[str]],
    sector_map: Dict[str, Optional[str]],
    cfg: PipelineConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Produces:
      - events_out: events with t0/t1 columns
      - event_targets_out: expanded ripple table with returns/abnormal returns
    """
    logging.info("Labeling events and expanding into ripple targets...")

    close = prices_close_wide.copy()
    close.index = pd.to_datetime(close.index).normalize()
    available_tickers = set(close.columns)

    event_rows = []
    target_rows = []
    dropped_no_prices = 0
    dropped_no_calendar = 0

    for r in events.itertuples(index=False):
        event_id = r.news_id
        primary = r.ticker
        published_at_utc = r.published_at_utc

        t0, t1 = assign_t0_t1(cfg, trading_days, published_at_utc)
        if t0 is None or t1 is None:
            dropped_no_calendar += 1
            continue

        # Ensure both days exist
        if t0 not in close.index or t1 not in close.index:
            dropped_no_calendar += 1
            continue

        # Collect event row
        event_rows.append(
            {
                "event_id": event_id,
                "primary_ticker": primary,
                "published_at_utc": published_at_utc,
                "headline": r.headline,
                "source": r.source,
                "t0_date": t0,
                "t1_date": t1,
            }
        )

        # Expand targets
        targets = expand_targets_for_event(primary, competitor_map, sector_map, cfg)

        spy0 = close.at[t0, cfg.market_proxy] if cfg.market_proxy in available_tickers else np.nan
        spy1 = close.at[t1, cfg.market_proxy] if cfg.market_proxy in available_tickers else np.nan
        if pd.isna(spy0) or pd.isna(spy1) or spy0 == 0:
            # Without SPY we can't compute abnormal return
            dropped_no_prices += len(targets)
            continue

        spy_ret = (spy1 - spy0) / spy0

        for target_ticker, relation_type in targets:
            if target_ticker not in available_tickers:
                dropped_no_prices += 1
                continue
            c0 = close.at[t0, target_ticker]
            c1 = close.at[t1, target_ticker]
            if pd.isna(c0) or pd.isna(c1) or c0 == 0:
                dropped_no_prices += 1
                continue
            tgt_ret = (c1 - c0) / c0
            abnormal = tgt_ret - spy_ret
            big_move = int(abs(abnormal) >= cfg.big_move_threshold)

            target_rows.append(
                {
                    "event_id": event_id,
                    "primary_ticker": primary,
                    "target_ticker": target_ticker,
                    "relation_type": relation_type,
                    "published_at_utc": published_at_utc,
                    "t0_date": t0,
                    "t1_date": t1,
                    "target_close_t0": float(c0),
                    "target_close_t1": float(c1),
                    "spy_close_t0": float(spy0),
                    "spy_close_t1": float(spy1),
                    "target_return": float(tgt_ret),
                    "spy_return": float(spy_ret),
                    "abnormal_return": float(abnormal),
                    "big_move": big_move,
                }
            )

    events_out = pd.DataFrame(event_rows).drop_duplicates(subset=["event_id"]).sort_values(["primary_ticker", "published_at_utc"])
    targets_out = pd.DataFrame(target_rows).sort_values(["published_at_utc", "primary_ticker", "relation_type", "target_ticker"])

    logging.info(f"Events in: {len(events)} | events labeled: {len(events_out)}")
    logging.info(f"Targets labeled: {len(targets_out)} | dropped(no calendar): {dropped_no_calendar} | dropped(no prices): {dropped_no_prices}")

    return events_out, targets_out


# ---------------------------
# IO
# ---------------------------

def save_outputs(cfg: PipelineConfig, prices: pd.DataFrame, events: pd.DataFrame, targets: pd.DataFrame) -> None:
    ensure_dir(cfg.outputs_dir)

    # Prices
    prices_path_pq = os.path.join(cfg.outputs_dir, "prices.parquet")
    prices_path_csv = os.path.join(cfg.outputs_dir, "prices.csv")
    prices.to_parquet(prices_path_pq, index=False)
    prices.to_csv(prices_path_csv, index=False)

    # Events
    events_path_pq = os.path.join(cfg.outputs_dir, "events.parquet")
    events_path_csv = os.path.join(cfg.outputs_dir, "events.csv")
    events.to_parquet(events_path_pq, index=False)
    events.to_csv(events_path_csv, index=False)

    # Event targets
    targets_path_pq = os.path.join(cfg.outputs_dir, "event_targets.parquet")
    targets_path_csv = os.path.join(cfg.outputs_dir, "event_targets.csv")
    targets.to_parquet(targets_path_pq, index=False)
    targets.to_csv(targets_path_csv, index=False)

    logging.info(f"Saved outputs to: {cfg.outputs_dir}")
    logging.info(f"  - {prices_path_pq}")
    logging.info(f"  - {events_path_pq}")
    logging.info(f"  - {targets_path_pq}")


# ---------------------------
# Main pipeline
# ---------------------------

def pipeline(cfg: PipelineConfig) -> None:
    ensure_dir(cfg.outputs_dir)
    ensure_dir(cfg.data_dir)

    # Step 1: News
    news = fetch_news(cfg)
    logging.info(f"News rows: {len(news)} (after standardize+dedupe)")

    # Step 2: Sector metadata (best-effort)
    sector_map = fetch_sector_map(cfg.tickers)

    # Step 3: Determine required price tickers: universe + SPY + sector ETFs + proxy ETFs
    etfs = set([cfg.market_proxy])
    for t in cfg.tickers:
        sec = sector_map.get(t)
        e = sector_to_etf(sec)
        p = sector_to_proxy_etf(sec)
        if e:
            etfs.add(e)
        if p:
            etfs.add(p)

    price_tickers = sorted(set(cfg.tickers) | etfs)

    # Step 4: Prices
    prices = fetch_daily_prices(price_tickers, cfg.start, cfg.end)
    logging.info(f"Price rows: {len(prices)} for {prices['ticker'].nunique()} tickers")

    close_wide = pivot_close(prices)
    if cfg.market_proxy not in close_wide.columns:
        raise RuntimeError(f"{cfg.market_proxy} missing from price data. Cannot compute abnormal returns.")

    # Step 5: Trading days from SPY
    trading_days = build_trading_days(prices, cfg.market_proxy)
    trading_days_set = set(trading_days)

    # Step 6: Competitors from correlation (uses full range; for stricter research use rolling pre-event later)
    rets_wide = compute_daily_returns(close_wide).dropna(how="all")
    comp_map = build_competitor_map(cfg.tickers, rets_wide, cfg.k_competitors, cfg.min_corr_abs)

    # Step 7: Label ripple
    events_out, targets_out = label_event_targets(
        events=news.rename(columns={"news_id": "news_id"}),
        prices_close_wide=close_wide,
        trading_days=trading_days,
        competitor_map=comp_map,
        sector_map=sector_map,
        cfg=cfg,
    )

    # Summary
    if not targets_out.empty:
        pct_big = 100.0 * targets_out["big_move"].mean()
        logging.info(f"BIG_MOVE rate: {pct_big:.2f}% at threshold={cfg.big_move_threshold:.3f}")
        logging.info(f"Unique primary tickers in events: {events_out['primary_ticker'].nunique()}")

    # Save
    save_outputs(cfg, prices, events_out, targets_out)


# ---------------------------
# CLI
# ---------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate ripple dataset (events + event_targets).")
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_UNIVERSE_30, help="List of primary tickers (default: built-in ~30).")
    ap.add_argument("--k_competitors", type=int, default=5, help="Top-K competitors by abs correlation.")
    ap.add_argument("--threshold", type=float, default=0.02, help="BIG_MOVE threshold on abs(abnormal_return).")
    ap.add_argument("--min_corr_abs", type=float, default=0.15, help="Min abs correlation to keep as competitor.")
    ap.add_argument("--outputs_dir", default="outputs")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--sample_news", default="sample_news.csv")
    return ap.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    cfg = PipelineConfig(
        tickers=args.tickers,
        start=args.start,
        end=args.end,
        k_competitors=args.k_competitors,
        big_move_threshold=args.threshold,
        min_corr_abs=args.min_corr_abs,
        outputs_dir=args.outputs_dir,
        data_dir=args.data_dir,
        sample_news_filename=args.sample_news,
    )
    pipeline(cfg)


if __name__ == "__main__":
    main()
