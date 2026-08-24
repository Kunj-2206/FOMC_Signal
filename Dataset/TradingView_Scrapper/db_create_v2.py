"""
Ripple Dataset Generator (CSV-only) - Optimized V1.5

Creates:
1) outputs/events.csv         (one row per news event)
2) outputs/event_targets.csv  (ripple table: one row per (event_id, target_ticker))
3) outputs/prices.csv         (daily OHLCV for all tickers used)

Key improvements:
- CSV only (no pyarrow)
- NewsAPI clamp (free tier), clean 426 handling
- ticker->query mapping (fixes low coverage)
- longer price history for correlations (competitors)
- source filtering (remove junk)
- different move thresholds for ETF vs stock
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, time, timezone
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
import yfinance as yf

try:
    import requests
except ImportError:
    requests = None

try:
    from zoneinfo import ZoneInfo  # py>=3.9
except Exception:
    from pytz import timezone as ZoneInfo  # type: ignore


NY_TZ = ZoneInfo("America/New_York")


# ---------------------------
# Universe & mappings
# ---------------------------

DEFAULT_UNIVERSE_30 = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "ORCL", "IBM", "INTC",
    "AMD", "QCOM", "AVGO", "ADBE", "CRM", "CSCO", "NFLX", "TSM", "ASML", "TXN",
    "SAP", "UBER", "SHOP", "SNOW", "PLTR", "NOW", "INTU", "PYPL", "ARM", "DELL"
]

# Sector ETF mapping (SPDR)
SECTOR_ETF_BY_SECTOR = {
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

# Simple “ecosystem proxy” ETF mapping by sector (optional)
PROXY_ETF_BY_SECTOR = {
    "Technology": "SOXX",  # semis proxy
    # keep minimal; expand later
}

# This is THE key fix: NewsAPI must search by company name, not ticker token.
# Add/adjust over time. For unknown tickers, fallback query uses quoted company ticker.
TICKER_QUERY_MAP = {
    "AAPL": '"Apple" OR "Apple Inc" OR AAPL',
    "MSFT": '"Microsoft" OR "Microsoft Corp" OR MSFT',
    "AMZN": '"Amazon" OR "Amazon.com" OR AMZN',
    "GOOGL": '"Google" OR "Alphabet" OR GOOGL',
    "META": '"Meta Platforms" OR "Facebook" OR META',
    "NVDA": '"Nvidia" OR NVDA',
    "TSLA": '"Tesla" OR TSLA',
    "ORCL": '"Oracle" OR ORCL',
    "IBM": '"IBM" OR "International Business Machines" OR IBM',
    "INTC": '"Intel" OR INTC',
    "AMD": '"Advanced Micro Devices" OR AMD',
    "QCOM": '"Qualcomm" OR QCOM',
    "AVGO": '"Broadcom" OR AVGO',
    "ADBE": '"Adobe" OR ADBE',
    "CRM": '"Salesforce" OR CRM',
    "CSCO": '"Cisco" OR CSCO',
    "NFLX": '"Netflix" OR NFLX',
    "TSM": '"TSMC" OR "Taiwan Semiconductor" OR TSM',
    "ASML": '"ASML" OR ASML',
    "TXN": '"Texas Instruments" OR TXN',
    "SAP": '"SAP" OR "SAP SE" OR SAP',
    "UBER": '"Uber" OR UBER',
    "SHOP": '"Shopify" OR SHOP',
    "SNOW": '"Snowflake" OR SNOW',
    "PLTR": '"Palantir" OR PLTR',
    "NOW": '"ServiceNow" OR NOW',
    "INTU": '"Intuit" OR INTU',
    "PYPL": '"PayPal" OR PYPL',
    "ARM": '"Arm Holdings" OR ARM',
    "DELL": '"Dell" OR "Dell Technologies" OR DELL',
}

# Basic source hygiene:
# You can start with a denylist (removes obvious garbage),
# and later move to an allowlist for higher precision.
BAD_SOURCE_SUBSTRINGS = {
    "pypi", "github", "rlsbb", "sqlservercentral", "visualstudio",
    "applech2", "macdailynews", "slashdot"  # optional: may keep slashdot if you want tech chatter
}


@dataclass
class PipelineConfig:
    tickers: List[str]
    # News window
    news_start: str
    news_end: str

    # Price history window (for correlations and labels)
    price_start: str
    price_end: str

    k_competitors: int = 5
    min_corr_abs: float = 0.2

    # Move thresholds
    stock_big_move_threshold: float = 0.02   # 2%
    etf_big_move_threshold: float = 0.03     # 3% (reduce false positives like SOXX)

    outputs_dir: str = "outputs"
    data_dir: str = "data"
    sample_news_filename: str = "sample_news.csv"

    market_proxy: str = "SPY"
    market_close_time: time = time(16, 0)

    # NewsAPI constraints (free tier reality)
    newsapi_max_days: int = 30
    newsapi_page_size: int = 100
    newsapi_max_pages: int = 2


# ---------------------------
# Logging
# ---------------------------

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


# ---------------------------
# Utils
# ---------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def sha1_12(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]

def to_datetime_utc(x) -> pd.Timestamp:
    ts = pd.to_datetime(x, utc=True, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Cannot parse datetime: {x}")
    return ts

def utc_to_ny(ts_utc: pd.Timestamp) -> pd.Timestamp:
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    return ts_utc.tz_convert(NY_TZ)

def parse_date(s: str) -> datetime.date:
    return pd.to_datetime(s).date()

def clamp_newsapi_dates(news_start: str, news_end: str, max_days: int) -> Tuple[str, str]:
    """
    NewsAPI free/dev tier effectively supports only recent history.
    Clamp the user-specified window to [today-max_days, today].
    """
    today = datetime.now(timezone.utc).date()
    end_dt = min(parse_date(news_end), today)
    start_dt = parse_date(news_start)

    min_start = end_dt - timedelta(days=max_days)
    if start_dt < min_start:
        start_dt = min_start

    return str(start_dt), str(end_dt)

def is_etf_symbol(ticker: str) -> bool:
    # Heuristic: treat the known ETFs + SPY as ETFs
    return ticker in {"SPY", "XLK", "XLY", "XLC", "XLF", "XLE", "XLV", "XLI", "XLB", "XLU", "XLRE", "XLP", "SOXX", "LIT", "IGV", "SKYY", "KRE", "KBE"}


# ---------------------------
# Prices
# ---------------------------

def fetch_daily_prices(all_tickers: List[str], start: str, end: str) -> pd.DataFrame:
    logging.info(f"Fetching daily prices for {len(all_tickers)} tickers via yfinance: {start} -> {end}")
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

    rows = []
    if isinstance(data.columns, pd.MultiIndex):
        for t in all_tickers:
            if t not in data.columns.get_level_values(0):
                continue
            df_t = data[t].copy()
            df_t["ticker"] = t
            df_t = df_t.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
            df_t["date"] = pd.to_datetime(df_t.index).normalize()
            rows.append(df_t[["date", "ticker", "open", "high", "low", "close", "volume"]])
        prices = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    else:
        # single ticker case
        t = all_tickers[0]
        df_t = data.copy()
        df_t["ticker"] = t
        df_t = df_t.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
        df_t["date"] = pd.to_datetime(df_t.index).normalize()
        prices = df_t[["date", "ticker", "open", "high", "low", "close", "volume"]].reset_index(drop=True)

    prices = prices.dropna(subset=["close"]).copy()
    return prices


def pivot_close(prices: pd.DataFrame) -> pd.DataFrame:
    wide = prices.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
    wide.index = pd.to_datetime(wide.index).normalize()
    return wide

def compute_daily_returns(close_wide: pd.DataFrame) -> pd.DataFrame:
    rets = close_wide.pct_change().replace([np.inf, -np.inf], np.nan)
    return rets


# ---------------------------
# Sector metadata (best-effort)
# ---------------------------

def fetch_sector_map(tickers: List[str]) -> Dict[str, Optional[str]]:
    logging.info("Fetching sector classification (best-effort) via yfinance Ticker.info...")
    out: Dict[str, Optional[str]] = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info
            out[t] = info.get("sector")
        except Exception:
            out[t] = None
    return out

def sector_etf(sector: Optional[str]) -> Optional[str]:
    if not sector:
        return None
    return SECTOR_ETF_BY_SECTOR.get(sector)

def proxy_etf(sector: Optional[str]) -> Optional[str]:
    if not sector:
        return None
    return PROXY_ETF_BY_SECTOR.get(sector)


# ---------------------------
# Competitors (correlation-based)
# ---------------------------

def build_competitor_map(
    tickers: List[str],
    returns_wide: pd.DataFrame,
    k: int,
    min_corr_abs: float,
) -> Dict[str, List[str]]:
    """
    Competitors = top-k correlated tickers by abs correlation (excluding self),
    computed over the PRICE HISTORY window (not just news window).
    """
    logging.info("Building competitor map via correlation (needs long price history)...")
    tickers_present = [t for t in tickers if t in returns_wide.columns]
    corr = returns_wide[tickers_present].corr(min_periods=60)  # ~3 months min
    comp_map: Dict[str, List[str]] = {}
    for t in tickers:
        if t not in corr.columns:
            comp_map[t] = []
            continue
        s = corr[t].drop(labels=[t], errors="ignore").dropna()
        s = s.reindex(s.abs().sort_values(ascending=False).index)
        if min_corr_abs:
            s = s[s.abs() >= min_corr_abs]
        comp_map[t] = s.head(k).index.tolist()
    return comp_map


# ---------------------------
# News
# ---------------------------

def load_sample_news(data_dir: str, filename: str) -> pd.DataFrame:
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Sample news file not found at {path}. Create it with columns: ticker,published_at_utc,headline,source"
        )
    df = pd.read_csv(path)
    required = {"ticker", "published_at_utc", "headline", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"sample_news.csv missing columns: {missing}")
    return df


def standardize_news(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["published_at_utc"] = df["published_at_utc"].apply(to_datetime_utc)
    df["headline"] = df["headline"].astype(str).str.strip()
    df["source"] = df["source"].astype(str).fillna("unknown")

    df["published_date_utc"] = df["published_at_utc"].dt.date.astype(str)
    df["news_id"] = df.apply(
        lambda r: sha1_12(f"{r['ticker']}|{r['published_at_utc'].isoformat()}|{r['headline']}"),
        axis=1,
    )

    # Deduplicate same headline per ticker per day
    df["dedupe_key"] = df["ticker"] + "|" + df["published_date_utc"] + "|" + df["headline"]
    df = df.drop_duplicates(subset=["dedupe_key"]).drop(columns=["dedupe_key"])

    return df[["news_id", "ticker", "published_at_utc", "headline", "source"]].sort_values(["ticker", "published_at_utc"])


def filter_bad_sources(news: pd.DataFrame) -> pd.DataFrame:
    """
    Simple denylist filter: remove sources that are clearly not financial-news relevant.
    """
    n0 = len(news)
    src = news["source"].astype(str).str.lower()
    mask_bad = np.zeros(n0, dtype=bool)
    for bad in BAD_SOURCE_SUBSTRINGS:
        mask_bad |= src.str.contains(bad, na=False)
    out = news[~mask_bad].copy()
    logging.info(f"Source filter: kept {len(out)}/{n0} news rows (removed {n0-len(out)})")
    return out


def fetch_news_newsapi(cfg: PipelineConfig, api_key: str) -> pd.DataFrame:
    """
    Fetch from NewsAPI everything endpoint.
    Uses ticker->query mapping and clamps date range to free-tier window.
    """
    if requests is None:
        raise ImportError("requests not installed; cannot call NewsAPI. Install requests or use sample news.")

    base_url = "https://newsapi.org/v2/everything"
    from_date, to_date = clamp_newsapi_dates(cfg.news_start, cfg.news_end, cfg.newsapi_max_days)

    logging.info(f"NewsAPI date window (clamped): {from_date} -> {to_date}")

    rows = []
    for t in cfg.tickers:
        q = TICKER_QUERY_MAP.get(t, f'"{t}"')
        for page in range(1, cfg.newsapi_max_pages + 1):
            params = {
                "q": q,
                "from": from_date,
                "to": to_date,
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": cfg.newsapi_page_size,
                "page": page,
                "apiKey": api_key,
            }
            try:
                resp = requests.get(base_url, params=params, timeout=20)

                # Handle plan limits without printing URL (prevents key leakage)
                if resp.status_code == 426:
                    logging.warning(
                        f"NewsAPI 426 Upgrade Required for ticker={t}. "
                        f"Your plan likely can't access this query/date window. "
                        f"Consider smaller window or different provider."
                    )
                    break

                if resp.status_code == 429:
                    logging.warning("NewsAPI rate limit hit (429). Stop paging further.")
                    break

                resp.raise_for_status()
                payload = resp.json()
                articles = payload.get("articles", [])

                if not articles:
                    break

                for a in articles:
                    published = a.get("publishedAt")
                    title = (a.get("title") or "").strip()
                    source = ((a.get("source") or {}).get("name") or "unknown").strip()
                    if not published or not title:
                        continue
                    rows.append(
                        {
                            "ticker": t,
                            "published_at_utc": published,
                            "headline": title,
                            "source": source,
                        }
                    )

            except Exception as e:
                logging.warning(f"NewsAPI failed for ticker={t} page={page}: {type(e).__name__}: {e}")
                break

    return pd.DataFrame(rows)


def fetch_news(cfg: PipelineConfig) -> pd.DataFrame:
    api_key = os.environ.get("NEWSAPI_KEY", "").strip()
    api_key = 'c8832cc71a5e424bb805a4242e5104af'
    df = pd.DataFrame()
    if api_key:
        logging.info("News mode: NewsAPI (if it fails, will fallback to sample CSV)")
        try:
            df = fetch_news_newsapi(cfg, api_key)
        except Exception as e:
            logging.warning(f"NewsAPI mode failed: {type(e).__name__}: {e}")

    if df is None or df.empty:
        logging.info("News mode: offline sample CSV")
        df = load_sample_news(cfg.data_dir, cfg.sample_news_filename)

    df = standardize_news(df)
    df = df[df["ticker"].isin(cfg.tickers)].copy()
    df = filter_bad_sources(df)

    logging.info(f"News rows after standardize+dedupe+filter: {len(df)} | unique tickers: {df['ticker'].nunique()}")
    return df


# ---------------------------
# Trading calendar alignment (using SPY dates)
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
    for td in trading_days:
        if td >= d:
            return td
    return None


def trading_day_after(trading_days: List[pd.Timestamp], d: pd.Timestamp) -> Optional[pd.Timestamp]:
    for i, td in enumerate(trading_days):
        if td == d:
            return trading_days[i + 1] if i + 1 < len(trading_days) else None
    nd = next_trading_day(trading_days, d)
    if nd is None:
        return None
    return trading_day_after(trading_days, nd)


def assign_t0_t1(cfg: PipelineConfig, trading_days_set: Set[pd.Timestamp], trading_days: List[pd.Timestamp], published_at_utc: pd.Timestamp) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    pub_ny = utc_to_ny(published_at_utc)
    pub_day = pd.Timestamp(pub_ny.date()).normalize()

    is_trading = pub_day in trading_days_set
    before_close = pub_ny.time() < cfg.market_close_time

    if is_trading and before_close:
        t0 = pub_day
    else:
        # if after close on trading day => next trading day
        if is_trading and not before_close:
            t0 = trading_day_after(trading_days, pub_day)
        else:
            # non-trading day => next trading day
            t0 = next_trading_day(trading_days, pub_day)

    if t0 is None:
        return None, None
    t1 = trading_day_after(trading_days, t0)
    return t0, t1


# ---------------------------
# Ripple expansion + labeling
# ---------------------------

def expand_targets_for_event(
    primary: str,
    competitor_map: Dict[str, List[str]],
    sector_map: Dict[str, Optional[str]],
    cfg: PipelineConfig,
) -> List[Tuple[str, str]]:
    targets: List[Tuple[str, str]] = [(primary, "self")]

    for c in competitor_map.get(primary, []):
        targets.append((c, "competitor"))

    sec = sector_map.get(primary)
    se = sector_etf(sec)
    if se:
        targets.append((se, "sector_etf"))
    pe = proxy_etf(sec)
    if pe and pe != se:
        targets.append((pe, "proxy_etf"))

    targets.append((cfg.market_proxy, "market"))

    # dedupe, preserve order
    seen = set()
    uniq = []
    for t, rel in targets:
        if t not in seen:
            seen.add(t)
            uniq.append((t, rel))
    return uniq


def label_events_and_targets(
    news: pd.DataFrame,
    close_wide: pd.DataFrame,
    trading_days: List[pd.Timestamp],
    competitor_map: Dict[str, List[str]],
    sector_map: Dict[str, Optional[str]],
    cfg: PipelineConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    trading_days = [pd.Timestamp(d).normalize() for d in trading_days]
    trading_days_set = set(trading_days)

    close = close_wide.copy()
    close.index = pd.to_datetime(close.index).normalize()
    available = set(close.columns)

    if cfg.market_proxy not in available:
        raise RuntimeError(f"{cfg.market_proxy} missing from price data. Cannot compute abnormal returns.")

    event_rows = []
    target_rows = []

    dropped_calendar = 0
    dropped_prices = 0

    for r in news.itertuples(index=False):
        event_id = r.news_id
        primary = r.ticker
        t0, t1 = assign_t0_t1(cfg, trading_days_set, trading_days, r.published_at_utc)
        if t0 is None or t1 is None:
            dropped_calendar += 1
            continue
        if t0 not in close.index or t1 not in close.index:
            dropped_calendar += 1
            continue

        spy0 = close.at[t0, cfg.market_proxy]
        spy1 = close.at[t1, cfg.market_proxy]
        if pd.isna(spy0) or pd.isna(spy1) or spy0 == 0:
            dropped_prices += 1
            continue
        spy_ret = (spy1 - spy0) / spy0

        event_rows.append({
            "event_id": event_id,
            "primary_ticker": primary,
            "published_at_utc": r.published_at_utc,
            "headline": r.headline,
            "source": r.source,
            "t0_date": t0,
            "t1_date": t1,
        })

        targets = expand_targets_for_event(primary, competitor_map, sector_map, cfg)
        for tgt, rel in targets:
            if tgt not in available:
                dropped_prices += 1
                continue
            c0 = close.at[t0, tgt]
            c1 = close.at[t1, tgt]
            if pd.isna(c0) or pd.isna(c1) or c0 == 0:
                dropped_prices += 1
                continue

            tgt_ret = (c1 - c0) / c0
            abnormal = tgt_ret - spy_ret

            thr = cfg.etf_big_move_threshold if is_etf_symbol(tgt) else cfg.stock_big_move_threshold
            big_move = int(abs(abnormal) >= thr)

            target_rows.append({
                "event_id": event_id,
                "primary_ticker": primary,
                "target_ticker": tgt,
                "relation_type": rel,
                "published_at_utc": r.published_at_utc,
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
                "threshold_used": thr,
            })

    events_out = pd.DataFrame(event_rows).drop_duplicates(subset=["event_id"]).sort_values(["primary_ticker", "published_at_utc"])
    targets_out = pd.DataFrame(target_rows).sort_values(["published_at_utc", "primary_ticker", "relation_type", "target_ticker"])

    logging.info(f"Events in: {len(news)} | events labeled: {len(events_out)} | dropped(no calendar): {dropped_calendar}")
    logging.info(f"Targets labeled: {len(targets_out)} | dropped(no prices): {dropped_prices}")

    return events_out, targets_out


# ---------------------------
# Save (CSV only)
# ---------------------------

def save_csv_outputs(cfg: PipelineConfig, prices: pd.DataFrame, events: pd.DataFrame, targets: pd.DataFrame) -> None:
    ensure_dir(cfg.outputs_dir)

    prices_path = os.path.join(cfg.outputs_dir, "prices.csv")
    events_path = os.path.join(cfg.outputs_dir, "events.csv")
    targets_path = os.path.join(cfg.outputs_dir, "event_targets.csv")

    prices.to_csv(prices_path, index=False, float_format="%.10f")
    events.to_csv(events_path, index=False)
    targets.to_csv(targets_path, index=False, float_format="%.10f")

    logging.info("Saved outputs:")
    logging.info(f"  - {prices_path}")
    logging.info(f"  - {events_path}")
    logging.info(f"  - {targets_path}")


# ---------------------------
# Pipeline
# ---------------------------

def pipeline(cfg: PipelineConfig) -> None:
    ensure_dir(cfg.outputs_dir)
    ensure_dir(cfg.data_dir)

    # 1) Fetch news (recent window)
    news = fetch_news(cfg)
    if news.empty:
        raise RuntimeError("No news rows available after filtering. Check NewsAPI key, query map, or sample_news.csv.")

    # 2) Fetch sector info (best effort)
    sector_map = fetch_sector_map(cfg.tickers)

    # 3) Build full ticker set needed for prices
    etfs = {cfg.market_proxy}
    for t in cfg.tickers:
        sec = sector_map.get(t)
        se = sector_etf(sec)
        pe = proxy_etf(sec)
        if se:
            etfs.add(se)
        if pe:
            etfs.add(pe)

    # We also want competitors to be available in price data (they come from the universe itself here)
    price_tickers = sorted(set(cfg.tickers) | etfs)

    # 4) Fetch prices over LONGER window
    prices = fetch_daily_prices(price_tickers, cfg.price_start, cfg.price_end)
    close_wide = pivot_close(prices)

    # 5) Compute competitor map using long returns history
    returns_wide = compute_daily_returns(close_wide).dropna(how="all")
    comp_map = build_competitor_map(cfg.tickers, returns_wide, cfg.k_competitors, cfg.min_corr_abs)

    # Logging competitor coverage
    nonempty = sum(1 for k, v in comp_map.items() if v)
    logging.info(f"Competitor coverage: {nonempty}/{len(cfg.tickers)} tickers have >=1 competitor (min_corr_abs={cfg.min_corr_abs})")

    # 6) Trading days from SPY
    trading_days = build_trading_days(prices, cfg.market_proxy)

    # 7) Label + expand ripple
    events_out, targets_out = label_events_and_targets(
        news=news.rename(columns={"news_id": "news_id"}),
        close_wide=close_wide,
        trading_days=trading_days,
        competitor_map=comp_map,
        sector_map=sector_map,
        cfg=cfg,
    )

    if targets_out.empty:
        raise RuntimeError("No labeled targets produced. Check date windows and price availability.")

    # 8) Summary
    logging.info(f"Unique primary tickers in events: {events_out['primary_ticker'].nunique()}")
    logging.info(f"Avg targets/event: {targets_out.groupby('event_id').size().mean():.2f}")
    logging.info(f"BIG_MOVE overall rate: {targets_out['big_move'].mean():.4f}")

    # 9) Save
    save_csv_outputs(cfg, prices, events_out, targets_out)


# ---------------------------
# CLI
# ---------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate ripple dataset (CSV-only).")

    ap.add_argument("--news_start", required=True, help="YYYY-MM-DD (news)")
    ap.add_argument("--news_end", required=True, help="YYYY-MM-DD (news)")

    ap.add_argument("--price_lookback_days", type=int, default=365, help="Price history lookback in days (for competitors).")
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_UNIVERSE_30, help="Primary tickers universe (default ~30).")

    ap.add_argument("--k_competitors", type=int, default=5)
    ap.add_argument("--min_corr_abs", type=float, default=0.2)

    ap.add_argument("--stock_threshold", type=float, default=0.02)
    ap.add_argument("--etf_threshold", type=float, default=0.03)

    ap.add_argument("--outputs_dir", default="outputs")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--sample_news", default="sample_news.csv")

    return ap.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    news_start = args.news_start
    news_end = args.news_end

    # Price window is decoupled: long history ending at news_end (or today)
    end_dt = parse_date(news_end)
    price_start_dt = end_dt - timedelta(days=int(args.price_lookback_days))
    price_start = str(price_start_dt)
    price_end = str(min(end_dt, datetime.now(timezone.utc).date()))

    cfg = PipelineConfig(
        tickers=[t.upper() for t in args.tickers],
        news_start=news_start,
        news_end=news_end,
        price_start=price_start,
        price_end=price_end,
        k_competitors=args.k_competitors,
        min_corr_abs=args.min_corr_abs,
        stock_big_move_threshold=args.stock_threshold,
        etf_big_move_threshold=args.etf_threshold,
        outputs_dir=args.outputs_dir,
        data_dir=args.data_dir,
        sample_news_filename=args.sample_news,
    )

    pipeline(cfg)


if __name__ == "__main__":
    main()
