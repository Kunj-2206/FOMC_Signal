"""
FOMC Intraday Return Builder v3 — Twelve Data Primary
======================================================
WHY v2 FAILED:
  Polygon.io free tier returns 403 on historical intraday bars.
  Free tier only gives end-of-day data + 2yr delayed intraday.
  Hourly bars for 2018-2023 require Polygon paid plan ($29+/mo).

v3 SOLUTION — FREE sources that actually work for historical 1h bars:

  Source 1: TWELVE DATA (PRIMARY — recommended)
    - Free tier: 800 calls/day, 8 calls/min
    - History: 10+ years of 1h bars (covers 2018-2024 fully)
    - Sign up: https://twelvedata.com/register (free, no credit card)
    - Our 399 calls complete in ONE run (~50 min with rate limiting)

  Source 2: ALPACA MARKETS (ALTERNATIVE — also free)
    - Free tier: unlimited historical bars via paper trading account
    - History: 6+ years of 1h bars
    - Sign up: https://app.alpaca.markets/signup (free paper trading account)
    - Requires both APCA-API-KEY-ID and APCA-API-SECRET-KEY

  Source 3: POLYGON.IO (PAID ONLY for this use case)
    - Free tier: 403 on historical intraday (confirmed)
    - Stocks Starter ($29/mo): unlimited history, 1h bars back to 2003
    - Only use if you have a paid plan

  Source 4: YAHOO FINANCE (fallback)
    - 1h bars: last 730 days only → daily for everything else
    - Last resort, produces the noisy Tier 3 data we're trying to fix

USAGE:
  # OPTION A: Twelve Data (recommended free path)
  export TWELVEDATA_API_KEY="your_free_key"
  python fomc_intraday_v3.py

  # OPTION B: Alpaca (alternative free path)
  export ALPACA_API_KEY="your_key_id"
  export ALPACA_SECRET_KEY="your_secret"
  python fomc_intraday_v3.py --source alpaca

  # OPTION C: Polygon paid plan
  export POLYGON_API_KEY="your_paid_key"
  python fomc_intraday_v3.py --source polygon

OUTPUT:
  cache/intraday_1h/{source}/{TICKER}_{DATE}.json  — raw bars (cached)
  fomc_intraday_returns.csv                         — final dataset
  fomc_intraday_quality_report.txt                  — quality summary
"""

import os, sys, json, time, logging, argparse
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import requests
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

# ─── CONFIG ───────────────────────────────────────────────────────────────────

BANK_TICKERS = ["JPM", "BAC", "WFC", "GS", "MS", "C"]
BENCHMARK    = "SPY"
ALL_TICKERS  = BANK_TICKERS + [BENCHMARK]

MARKET_CAP = {"JPM": 670, "BAC": 340, "WFC": 230, "GS": 175, "MS": 155, "C": 130}

# API keys
TWELVEDATA_KEY = os.environ.get("TWELVEDATA_API_KEY", "")
ALPACA_KEY     = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET  = os.environ.get("ALPACA_SECRET_KEY", "")
POLYGON_KEY    = os.environ.get("POLYGON_API_KEY", "")

# Rate limits (seconds between calls)
RATE_LIMITS = {
    "twelvedata": 8.0,     # 8/min free tier → 7.5s + buffer
    "alpaca":     0.5,     # 200/min free tier
    "polygon":    0.15,    # paid tier only (100/min)
}

CACHE_DIR = Path("cache/intraday_1h")

# FOMC timestamps {date: {release_hour, emergency}}
FOMC_DATES = {
    "2024-12-18": (14, False), "2024-11-07": (14, False), "2024-09-18": (14, False),
    "2024-07-31": (14, False), "2024-06-12": (14, False), "2024-05-01": (14, False),
    "2024-03-20": (14, False), "2024-01-31": (14, False),
    "2023-12-13": (14, False), "2023-11-01": (14, False), "2023-09-20": (14, False),
    "2023-07-26": (14, False), "2023-06-14": (14, False), "2023-05-03": (14, False),
    "2023-03-22": (14, False), "2023-02-01": (14, False),
    "2022-12-14": (14, False), "2022-11-02": (14, False), "2022-09-21": (14, False),
    "2022-07-27": (14, False), "2022-06-15": (14, False), "2022-05-04": (14, False),
    "2022-03-16": (14, False), "2022-01-26": (14, False),
    "2021-12-15": (14, False), "2021-11-03": (14, False), "2021-09-22": (14, False),
    "2021-07-28": (14, False), "2021-06-16": (14, False), "2021-04-28": (14, False),
    "2021-03-17": (14, False), "2021-01-27": (14, False),
    "2020-12-16": (14, False), "2020-11-05": (14, False), "2020-09-16": (14, False),
    "2020-07-29": (14, False), "2020-06-10": (14, False), "2020-04-29": (14, False),
    "2020-03-15": (17, True),  # Sunday emergency — no market bars
    "2020-03-03": (10, True),  # Emergency cut
    "2020-01-29": (14, False),
    "2019-12-11": (14, False), "2019-10-30": (14, False), "2019-09-18": (14, False),
    "2019-07-31": (14, False), "2019-06-19": (14, False), "2019-05-01": (14, False),
    "2019-03-20": (14, False), "2019-01-30": (14, False),
    "2018-12-19": (14, False), "2018-11-08": (14, False), "2018-09-26": (14, False),
    "2018-08-01": (14, False), "2018-06-13": (14, False), "2018-05-02": (14, False),
    "2018-03-21": (14, False), "2018-01-31": (14, False),
}


# ═══════════════════════════════════════════════════════════════════════════════
# CACHE LAYER
# ═══════════════════════════════════════════════════════════════════════════════

def _cache_path(ticker: str, date_str: str, source: str) -> Path:
    return CACHE_DIR / source / f"{ticker}_{date_str}.json"

def _is_cached(ticker: str, date_str: str, source: str) -> bool:
    p = _cache_path(ticker, date_str, source)
    return p.exists() and p.stat().st_size > 10

def _save_cache(ticker: str, date_str: str, source: str, bars: list[dict]):
    p = _cache_path(ticker, date_str, source)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump({"ticker": ticker, "date": date_str, "source": source,
                    "n_bars": len(bars), "bars": bars}, f)

def _load_cache(ticker: str, date_str: str, source: str) -> list[dict] | None:
    p = _cache_path(ticker, date_str, source)
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f).get("bars", [])
    except (json.JSONDecodeError, KeyError):
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 1: TWELVE DATA (FREE, 10yr+ history)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_twelvedata(ticker: str, date_str: str) -> list[dict]:
    """
    Fetch 1h bars from Twelve Data for a single trading day.

    API: GET /time_series
      ?symbol=JPM
      &interval=1h
      &start_date=2022-03-16 09:00:00
      &end_date=2022-03-16 16:30:00
      &timezone=America/New_York

    Returns unified bar format: [{t: unix_ms, o, h, l, c, v}, ...]
    """
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol":     ticker,
        "interval":   "1h",
        "start_date": f"{date_str} 09:00:00",
        "end_date":   f"{date_str} 16:30:00",
        "timezone":   "America/New_York",
        "apikey":     TWELVEDATA_KEY,
    }

    resp = requests.get(url, params=params, timeout=20)

    # Handle rate limiting
    if resp.status_code == 429:
        log.warning("  Twelve Data rate limit hit. Waiting 60s...")
        time.sleep(60)
        resp = requests.get(url, params=params, timeout=20)

    resp.raise_for_status()
    data = resp.json()

    if data.get("status") == "error":
        log.debug(f"  Twelve Data error: {data.get('message', 'unknown')}")
        return []

    if "values" not in data or not data["values"]:
        return []

    bars = []
    for bar in data["values"]:
        try:
            dt = pd.Timestamp(bar["datetime"], tz=ET)
            bars.append({
                "t": int(dt.timestamp() * 1000),
                "o": float(bar["open"]),
                "h": float(bar["high"]),
                "l": float(bar["low"]),
                "c": float(bar["close"]),
                "v": int(bar.get("volume", 0)),
            })
        except (ValueError, KeyError) as e:
            log.debug(f"  Bad bar: {bar} → {e}")
            continue

    return sorted(bars, key=lambda x: x["t"])


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 2: ALPACA MARKETS (FREE paper trading account)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_alpaca(ticker: str, date_str: str) -> list[dict]:
    """
    Fetch 1h bars from Alpaca's data API (v2).

    Free paper trading account gives access to historical bars.
    API: GET /v2/stocks/{symbol}/bars
      ?timeframe=1Hour
      &start={date}T09:00:00-05:00
      &end={date}T17:00:00-05:00

    Requires headers: APCA-API-KEY-ID, APCA-API-SECRET-KEY
    """
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/bars"
    headers = {
        "APCA-API-KEY-ID":     ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
    }
    params = {
        "timeframe": "1Hour",
        "start":     f"{date_str}T09:00:00-05:00",
        "end":       f"{date_str}T17:00:00-05:00",
        "adjustment": "all",
        "feed":      "sip",
        "limit":     20,
    }

    resp = requests.get(url, headers=headers, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    if "bars" not in data or not data["bars"]:
        return []

    bars = []
    for bar in data["bars"]:
        try:
            dt = pd.Timestamp(bar["t"]).tz_convert(ET)
            bars.append({
                "t": int(dt.timestamp() * 1000),
                "o": float(bar["o"]),
                "h": float(bar["h"]),
                "l": float(bar["l"]),
                "c": float(bar["c"]),
                "v": int(bar.get("v", 0)),
            })
        except (ValueError, KeyError) as e:
            log.debug(f"  Bad Alpaca bar: {bar} → {e}")
            continue

    return sorted(bars, key=lambda x: x["t"])


# ═══════════════════════════════════════════════════════════════════════════════
# SOURCE 3: POLYGON.IO (PAID ONLY)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_polygon(ticker: str, date_str: str) -> list[dict]:
    """Polygon 1h bars — requires paid plan for historical intraday."""
    url = (
        f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/hour"
        f"/{date_str}/{date_str}"
        f"?adjusted=true&sort=asc&apiKey={POLYGON_KEY}"
    )
    resp = requests.get(url, timeout=15)
    if resp.status_code == 403:
        log.debug(f"  Polygon 403 — free tier can't access historical intraday")
        return []
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", [])


# ═══════════════════════════════════════════════════════════════════════════════
# DOWNLOAD ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def _get_fetcher(source: str):
    """Return (fetch_fn, api_key_present, delay)."""
    if source == "twelvedata":
        return fetch_twelvedata, bool(TWELVEDATA_KEY), RATE_LIMITS["twelvedata"]
    elif source == "alpaca":
        return fetch_alpaca, bool(ALPACA_KEY and ALPACA_SECRET), RATE_LIMITS["alpaca"]
    elif source == "polygon":
        return fetch_polygon, bool(POLYGON_KEY), RATE_LIMITS["polygon"]
    else:
        raise ValueError(f"Unknown source: {source}")


def download_all(source: str = "twelvedata"):
    """Download 1h bars for all tickers × all FOMC dates. Resume-safe via cache."""

    fetch_fn, has_key, delay = _get_fetcher(source)

    if not has_key:
        env_vars = {
            "twelvedata": "TWELVEDATA_API_KEY",
            "alpaca":     "ALPACA_API_KEY + ALPACA_SECRET_KEY",
            "polygon":    "POLYGON_API_KEY (paid plan required)",
        }
        signup_urls = {
            "twelvedata": "https://twelvedata.com/register",
            "alpaca":     "https://app.alpaca.markets/signup",
            "polygon":    "https://polygon.io/pricing",
        }
        log.error(f"\n  {env_vars[source]} not set.")
        log.error(f"  Sign up (free): {signup_urls[source]}")
        log.error(f"  Then: export {env_vars[source].split('+')[0].strip()}=\"your_key\"")
        sys.exit(1)

    dates = sorted(FOMC_DATES.keys())

    # Skip Sunday emergency (2020-03-15) — no market bars exist
    dates = [d for d in dates if not (FOMC_DATES[d][1] and FOMC_DATES[d][0] >= 17)]

    total = len(ALL_TICKERS) * len(dates)
    cached = sum(1 for t in ALL_TICKERS for d in dates if _is_cached(t, d, source))
    remaining = total - cached
    est_min = remaining * delay / 60

    log.info("=" * 70)
    log.info(f"DOWNLOADING 1H BARS — {source.upper()}")
    log.info("=" * 70)
    log.info(f"  Tickers: {ALL_TICKERS}")
    log.info(f"  FOMC dates: {len(dates)} (excl. Sunday emergency)")
    log.info(f"  Total calls needed: {total}")
    log.info(f"  Already cached: {cached}")
    log.info(f"  Remaining: {remaining}")
    log.info(f"  Rate limit: {delay}s between calls")
    log.info(f"  Estimated time: {est_min:.0f} min")
    log.info("")

    if remaining == 0:
        log.info("  All data cached! Proceeding to build returns...")
        return

    done = 0
    errors = 0

    for date_str in dates:
        for ticker in ALL_TICKERS:
            if _is_cached(ticker, date_str, source):
                continue

            try:
                bars = fetch_fn(ticker, date_str)
                _save_cache(ticker, date_str, source, bars)
                done += 1

                status = f"✓ {len(bars)} bars" if bars else "✗ empty"
                pct = (done + errors) / remaining * 100
                log.info(f"  [{done+errors}/{remaining}] ({pct:4.1f}%) "
                         f"{ticker} {date_str}: {status}")

            except Exception as e:
                errors += 1
                _save_cache(ticker, date_str, source, [])  # cache empty to skip on retry
                log.warning(f"  [{done+errors}/{remaining}] {ticker} {date_str}: FAILED — {e}")

            time.sleep(delay)

    log.info(f"\n  Done: {done} downloaded, {errors} errors, {cached} from cache")


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD RETURNS FROM CACHE
# ═══════════════════════════════════════════════════════════════════════════════

def bars_to_df(bars: list[dict]) -> pd.DataFrame:
    """Convert bar list to tz-aware DataFrame."""
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame(bars)
    df["timestamp"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(ET)
    df = df.set_index("timestamp").sort_index()
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    return df[["open", "high", "low", "close", "volume"]]


def compute_event_return(bars_df: pd.DataFrame, release_hour: int,
                          window: str = "extended") -> float | None:
    """
    Gürkaynak et al. (2005) event window:

    TIGHT: 13:00 bar close → 14:00 bar close  (1h FOMC reaction)
    EXTENDED: 13:00 bar close → 15:00 bar close  (2h, includes press conf)

    For 10:00 AM emergency: 09:00 bar close → 10:00 bar close
    """
    if bars_df.empty or len(bars_df) < 2:
        return None

    pre = bars_df[bars_df.index.hour < release_hour]
    if pre.empty:
        return None
    pre_price = float(pre["close"].iloc[-1])

    if window == "tight":
        post = bars_df[bars_df.index.hour == release_hour]
    elif window == "extended":
        post = bars_df[(bars_df.index.hour >= release_hour) &
                       (bars_df.index.hour <= release_hour + 1)]
    else:
        raise ValueError(f"Unknown window: {window}")

    if post.empty:
        return None
    post_price = float(post["close"].iloc[-1])

    if pre_price == 0:
        return None
    return round(((post_price - pre_price) / pre_price) * 100, 4)


def build_returns(source: str = "twelvedata", window: str = "tight") -> pd.DataFrame:
    """Build final return dataset from cached 1h bars."""
    log.info("\n" + "=" * 70)
    log.info(f"BUILDING RETURNS — {source}, window={window}")
    log.info("=" * 70)

    rows = []
    n_intraday = 0
    n_nodata = 0

    for date_str in sorted(FOMC_DATES.keys()):
        release_hour, is_emergency = FOMC_DATES[date_str]

        # Skip after-hours emergency (no bars)
        if is_emergency and release_hour >= 17:
            log.info(f"  {date_str}: SKIP (Sunday emergency, no market)")
            continue

        row = {"date": date_str, "release_hour": release_hour,
               "is_emergency": is_emergency, "window": window}

        # SPY benchmark
        spy_bars = _load_cache(BENCHMARK, date_str, source)
        spy_df = bars_to_df(spy_bars) if spy_bars else pd.DataFrame()
        spy_ret = compute_event_return(spy_df, release_hour, window)
        row["SPY_return"] = spy_ret

        # Bank tickers
        ticker_rets = {}
        for ticker in BANK_TICKERS:
            bars = _load_cache(ticker, date_str, source)
            bars_df = bars_to_df(bars) if bars else pd.DataFrame()
            ret = compute_event_return(bars_df, release_hour, window)

            row[ticker] = ret
            if ret is not None:
                ticker_rets[ticker] = ret
                if spy_ret is not None:
                    row[f"{ticker}_abnormal"] = round(ret - spy_ret, 4)

        if ticker_rets:
            n_intraday += 1

            # Equal-weighted
            row["avg_return_pct"] = round(np.mean(list(ticker_rets.values())), 4)

            # Cap-weighted
            total_cap = sum(MARKET_CAP[t] for t in ticker_rets)
            row["avg_return_capwt_pct"] = round(
                sum(MARKET_CAP[t] / total_cap * ticker_rets[t] for t in ticker_rets), 4)

            # Abnormal (EW and CW)
            if spy_ret is not None:
                abnormals = {t: ticker_rets[t] - spy_ret for t in ticker_rets}
                row["avg_abnormal_pct"] = round(np.mean(list(abnormals.values())), 4)
                row["avg_abnormal_capwt_pct"] = round(
                    sum(MARKET_CAP[t] / total_cap * abnormals[t] for t in abnormals), 4)

            row["data_resolution"] = f"{source}_1h"
        else:
            n_nodata += 1
            row["data_resolution"] = "no_data"

        row["tickers_available"] = len(ticker_rets)
        rows.append(row)

        status = f"{len(ticker_rets)}/6  avg={row.get('avg_return_pct', 'N/A')}"
        if isinstance(row.get('avg_return_pct'), float):
            status = f"{len(ticker_rets)}/6  avg={row['avg_return_pct']:+.3f}%"
        log.info(f"  {date_str}: {status}")

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    total = len(df)
    log.info(f"\n  RESULTS: {n_intraday}/{total} intraday ({n_intraday/max(total,1):.0%}), "
             f"{n_nodata} no data")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# COMPARISON & REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def compare_with_daily(df: pd.DataFrame):
    """Compare intraday event returns vs original daily returns."""
    for path in [Path("fomc_dataset.csv"), Path("/mnt/project/fomc_dataset.csv")]:
        if path.exists():
            daily = pd.read_csv(path)
            daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
            break
    else:
        log.info("  No fomc_dataset.csv found for comparison.")
        return

    merged = df.merge(
        daily[["date", "avg_return_pct"]].rename(columns={"avg_return_pct": "daily_return"}),
        on="date", how="inner"
    )
    valid = merged.dropna(subset=["avg_return_pct", "daily_return"])
    if len(valid) < 5:
        return

    corr = valid["avg_return_pct"].corr(valid["daily_return"])
    sign_agree = ((valid["avg_return_pct"] > 0) == (valid["daily_return"] > 0)).mean()
    intra_std = valid["avg_return_pct"].std()
    daily_std = valid["daily_return"].std()

    log.info(f"\n  INTRADAY vs DAILY COMPARISON (n={len(valid)}):")
    log.info(f"    Correlation:      {corr:.3f}")
    log.info(f"    Sign agreement:   {sign_agree:.1%}")
    log.info(f"    Intraday std:     {intra_std:.4f}%")
    log.info(f"    Daily std:        {daily_std:.4f}%")
    log.info(f"    Noise reduction:  {(1 - intra_std/daily_std)*100:+.1f}%")

    # Top disagreements
    valid = valid.copy()
    valid["diff"] = (valid["avg_return_pct"] - valid["daily_return"]).abs()
    top = valid.nlargest(5, "diff")
    log.info(f"\n    Biggest discrepancies:")
    for _, r in top.iterrows():
        log.info(f"      {r['date']}: intraday={r['avg_return_pct']:+.3f}%  "
                 f"daily={r['daily_return']:+.3f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="FOMC Intraday v3 — Twelve Data Primary")
    parser.add_argument("--source", default="twelvedata",
                        choices=["twelvedata", "alpaca", "polygon"],
                        help="Data source (default: twelvedata)")
    parser.add_argument("--window", default="tight", choices=["tight", "extended"])
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download, build from existing cache only")
    parser.add_argument("--output-dir", default=".")

    args = parser.parse_args()
    out_dir = Path(args.output_dir)

    # Auto-detect source from available keys
    if args.source == "twelvedata" and not TWELVEDATA_KEY:
        if ALPACA_KEY and ALPACA_SECRET:
            log.info("No Twelve Data key found, but Alpaca keys detected. Using Alpaca.")
            args.source = "alpaca"
        elif POLYGON_KEY:
            log.info("No Twelve Data key found, but Polygon key detected. Using Polygon.")
            args.source = "polygon"

    log.info("=" * 70)
    log.info("FOMC INTRADAY RETURN BUILDER v3")
    log.info("=" * 70)
    log.info(f"  Source: {args.source}")
    log.info(f"  Window: {args.window}")
    log.info(f"  Keys: TwelveData={'✓' if TWELVEDATA_KEY else '✗'}  "
             f"Alpaca={'✓' if ALPACA_KEY else '✗'}  "
             f"Polygon={'✓' if POLYGON_KEY else '✗'}")

    # Download
    if not args.skip_download:
        download_all(source=args.source)

    # Build returns
    df = build_returns(source=args.source, window=args.window)

    # Compare
    compare_with_daily(df)

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "fomc_intraday_returns.csv"
    df.to_csv(csv_path, index=False)
    log.info(f"\n  Saved → {csv_path}")

    # Print summary
    log.info(f"\n  Coverage: {(df['data_resolution'] != 'no_data').mean():.0%} intraday")
    log.info(f"  Dates: {df['date'].min()} → {df['date'].max()}")
    if "avg_return_pct" in df.columns:
        valid = df["avg_return_pct"].dropna()
        log.info(f"  Returns: mean={valid.mean():+.4f}%  std={valid.std():.4f}%  n={len(valid)}")


if __name__ == "__main__":
    main()