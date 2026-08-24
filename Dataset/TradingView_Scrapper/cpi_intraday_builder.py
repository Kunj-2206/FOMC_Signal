"""
cpi_intraday_builder.py
========================
Downloads intraday 1h bars for CPI release dates and computes
event-window returns for the dependent variable (CPI-day bank reaction).

CPI releases at 8:30 AM ET. Two windows:
  - Full session: 8:30 AM → 4:00 PM (captures entire post-release reaction)
  - Tight 2h: 8:30 AM → 10:30 AM (immediate reaction only)

Uses Alpaca Markets (same free paper trading account as FOMC download).

This closes the reviewer's remaining data concern:
  "The CPI-side return window is still daily close-to-close"

USAGE:
  export ALPACA_API_KEY="your_key_id"
  export ALPACA_SECRET_KEY="your_secret"
  python cpi_intraday_builder.py

OUTPUT:
  cache/intraday_1h_cpi/alpaca/{TICKER}_{DATE}.json  — cached bars
  cpi_intraday_returns.csv                             — event-window returns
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

BANK_TICKERS = ["JPM", "BAC", "WFC", "GS", "MS", "C"]
BENCHMARK    = "SPY"
ALL_TICKERS  = BANK_TICKERS + [BENCHMARK]
MARKET_CAP   = {"JPM": 670, "BAC": 340, "WFC": 230, "GS": 175, "MS": 155, "C": 130}

ALPACA_KEY    = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET = os.environ.get("ALPACA_SECRET_KEY", "")
ALPACA_DELAY  = 0.5  # 200 calls/min

CACHE_DIR = Path("cache/intraday_1h_cpi/alpaca")


# ═══════════════════════════════════════════════════════════════════════════════
# CPI DATE TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def load_cpi_dates() -> list[str]:
    """Load CPI event dates from documents_with_consensus.csv."""
    for path in [Path("documents_with_consensus.csv"),
                 Path("documents_with_intraday.csv"),
                 Path("documents_with_intraday_v2.csv")]:
        if path.exists():
            df = pd.read_csv(path)
            cpi = df[(df["event_type"] == "CPI") & (df["date"] >= "2018-01-01")]
            dates = sorted(cpi["date"].unique().tolist())
            log.info(f"  Loaded {len(dates)} CPI dates (2018+) from {path}")
            return dates

    raise FileNotFoundError("No pipeline dataset found for CPI dates!")


# ═══════════════════════════════════════════════════════════════════════════════
# CACHE + ALPACA FETCHER (reuse from FOMC script)
# ═══════════════════════════════════════════════════════════════════════════════

def _cache_path(ticker: str, date_str: str) -> Path:
    return CACHE_DIR / f"{ticker}_{date_str}.json"

def _is_cached(ticker: str, date_str: str) -> bool:
    p = _cache_path(ticker, date_str)
    return p.exists() and p.stat().st_size > 10

def _save_cache(ticker: str, date_str: str, bars: list[dict]):
    p = _cache_path(ticker, date_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump({"ticker": ticker, "date": date_str, "bars": bars}, f)

def _load_cache(ticker: str, date_str: str) -> list[dict] | None:
    p = _cache_path(ticker, date_str)
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f).get("bars", [])
    except (json.JSONDecodeError, KeyError):
        return None


def fetch_alpaca(ticker: str, date_str: str) -> list[dict]:
    """Fetch 1h bars from Alpaca for a single trading day."""
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/bars"
    headers = {
        "APCA-API-KEY-ID":     ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
    }
    params = {
        "timeframe":  "1Hour",
        "start":      f"{date_str}T04:00:00-05:00",
        "end":        f"{date_str}T20:00:00-05:00",
        "adjustment": "all",
        "feed":       "sip",
        "limit":      20,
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
        except (ValueError, KeyError):
            continue

    return sorted(bars, key=lambda x: x["t"])


# ═══════════════════════════════════════════════════════════════════════════════
# DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════════

def download_all(dates: list[str]):
    """Download 1h bars for all tickers × all CPI dates."""
    if not ALPACA_KEY or not ALPACA_SECRET:
        log.error("ALPACA_API_KEY and ALPACA_SECRET_KEY required.")
        log.error("Set them and re-run.")
        sys.exit(1)

    total = len(ALL_TICKERS) * len(dates)
    cached = sum(1 for t in ALL_TICKERS for d in dates if _is_cached(t, d))
    remaining = total - cached

    log.info(f"  Total calls: {total}, cached: {cached}, remaining: {remaining}")
    log.info(f"  Estimated time: {remaining * ALPACA_DELAY / 60:.1f} min")

    if remaining == 0:
        log.info("  All cached!")
        return

    done = 0
    for date_str in dates:
        for ticker in ALL_TICKERS:
            if _is_cached(ticker, date_str):
                continue

            try:
                bars = fetch_alpaca(ticker, date_str)
                _save_cache(ticker, date_str, bars)
                done += 1
                status = f"✓ {len(bars)} bars" if bars else "✗ empty"
                if done % 50 == 0 or done == remaining:
                    log.info(f"  [{done}/{remaining}] {ticker} {date_str}: {status}")
            except Exception as e:
                _save_cache(ticker, date_str, [])
                log.warning(f"  {ticker} {date_str}: FAILED — {e}")

            time.sleep(ALPACA_DELAY)

    log.info(f"  Download complete: {done} fetched")


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD RETURNS
# ═══════════════════════════════════════════════════════════════════════════════

def bars_to_df(bars: list[dict]) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame(bars)
    df["timestamp"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(ET)
    df = df.set_index("timestamp").sort_index()
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    return df[["open", "high", "low", "close", "volume"]]


def compute_cpi_return(bars_df: pd.DataFrame, window: str = "full") -> float | None:
    """
    CPI event-window return.

    CPI releases at 8:30 AM ET.

    FULL SESSION: prior close (use 9:00 AM bar open as proxy for 8:30 reaction start)
                  → 4:00 PM close (last bar close)
      Pre:  close of last bar before 9:00 AM (or open of 9:00 bar)
      Post: close of last bar of the day

    TIGHT 2H: 9:00 AM bar open → 10:00 AM bar close
      Captures the immediate 2-hour CPI reaction

    Note: Alpaca 1h bars snap to the hour, so the 9:00 AM bar (9:00-10:00)
    contains the 8:30 AM release reaction. Pre-bar is the prior day close
    proxied by the 9:00 AM bar open.
    """
    if bars_df.empty or len(bars_df) < 2:
        return None

    if window == "full":
        # Pre: open of 9:00 AM bar (approximates 8:30 AM price at session open)
        # This captures the gap from prior close to CPI reaction
        open_bars = bars_df[bars_df.index.hour == 9]
        if open_bars.empty:
            # Try earliest available bar
            open_bars = bars_df.head(1)
        pre_price = float(open_bars["open"].iloc[0])

        # Post: close of last bar of the day
        post_price = float(bars_df["close"].iloc[-1])

    elif window == "tight":
        # Pre: open of 9:00 AM bar
        open_bars = bars_df[bars_df.index.hour == 9]
        if open_bars.empty:
            return None
        pre_price = float(open_bars["open"].iloc[0])

        # Post: close of 10:00 AM bar (2h after release)
        post_bars = bars_df[bars_df.index.hour == 10]
        if post_bars.empty:
            return None
        post_price = float(post_bars["close"].iloc[0])

    else:
        raise ValueError(f"Unknown window: {window}")

    if pre_price == 0:
        return None
    return round(((post_price - pre_price) / pre_price) * 100, 4)


def build_returns(dates: list[str]) -> pd.DataFrame:
    """Build CPI intraday returns from cached bars."""
    log.info("\n  Building CPI intraday returns...")

    rows = []
    n_good = 0

    for date_str in dates:
        row = {"date": date_str}

        # SPY benchmark
        spy_bars = _load_cache(BENCHMARK, date_str)
        spy_df = bars_to_df(spy_bars) if spy_bars else pd.DataFrame()

        for win_label, win_key in [("full", "full"), ("tight_2h", "tight")]:
            spy_ret = compute_cpi_return(spy_df, win_key) if not spy_df.empty else None
            row[f"SPY_{win_label}"] = spy_ret

            # Bank tickers
            ticker_rets = {}
            for ticker in BANK_TICKERS:
                bars = _load_cache(ticker, date_str)
                bars_df = bars_to_df(bars) if bars else pd.DataFrame()
                ret = compute_cpi_return(bars_df, win_key) if not bars_df.empty else None
                row[f"{ticker}_{win_label}"] = ret
                if ret is not None:
                    ticker_rets[ticker] = ret

            if ticker_rets:
                # Equal-weighted
                row[f"cpi_return_{win_label}"] = round(np.mean(list(ticker_rets.values())), 4)

                # Cap-weighted
                total_cap = sum(MARKET_CAP[t] for t in ticker_rets)
                row[f"cpi_return_capwt_{win_label}"] = round(
                    sum(MARKET_CAP[t] / total_cap * ticker_rets[t] for t in ticker_rets), 4)

                # Abnormal
                if spy_ret is not None:
                    abnormals = [ticker_rets[t] - spy_ret for t in ticker_rets]
                    row[f"cpi_abnormal_{win_label}"] = round(np.mean(abnormals), 4)

            row[f"tickers_{win_label}"] = len(ticker_rets)

        if row.get("cpi_return_full") is not None:
            n_good += 1

        rows.append(row)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    log.info(f"  Built returns: {n_good}/{len(df)} CPI dates with data")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL TEST: Does using intraday CPI returns change the cross-event signal?
# ═══════════════════════════════════════════════════════════════════════════════

def test_signal(cpi_intraday: pd.DataFrame):
    """
    Re-test FOMC→CPI cross-event signal using intraday CPI returns
    as the DEPENDENT variable (instead of daily CPI close-to-close).
    """
    log.info("\n" + "=" * 70)
    log.info("CROSS-EVENT SIGNAL: Daily vs Intraday CPI RETURNS")
    log.info("=" * 70)

    # Load pipeline dataset for prior FOMC returns
    for path in [Path("documents_with_intraday_v2.csv"),
                 Path("documents_with_intraday.csv"),
                 Path("documents_with_consensus.csv")]:
        if path.exists():
            pipeline = pd.read_csv(path)
            log.info(f"  Using {path} for prior FOMC returns")
            break
    else:
        log.warning("  No pipeline dataset found — skipping signal test")
        return

    pipeline["date"] = pd.to_datetime(pipeline["date"])
    cpi_pipeline = pipeline[pipeline["event_type"] == "CPI"].copy()
    cpi_pipeline["year"] = cpi_pipeline["date"].dt.year

    # Merge intraday CPI returns
    cpi_intraday["date"] = pd.to_datetime(cpi_intraday["date"])
    merged = cpi_pipeline.merge(
        cpi_intraday[["date", "cpi_return_full", "cpi_return_tight_2h",
                       "cpi_return_capwt_full", "cpi_abnormal_full"]],
        on="date", how="left"
    )

    active = merged[merged["year"] >= 2021]

    # Signal columns to use as predictor (FOMC side)
    fomc_cols = [
        ("FOMC daily", "prior_fomc_daily"),
        ("FOMC intraday", "prior_fomc_tight"),
    ]

    # CPI return columns (dependent variable)
    cpi_cols = [
        ("CPI daily (original)", "avg_return_pct"),
        ("CPI intraday full", "cpi_return_full"),
        ("CPI intraday 2h", "cpi_return_tight_2h"),
        ("CPI intraday cap-wt", "cpi_return_capwt_full"),
    ]

    from scipy import stats

    log.info(f"\n  Active period (2021+):")
    log.info(f"  {'FOMC predictor':<20s} × {'CPI outcome':<25s} → {'ρ':>7s} {'p':>8s} {'n':>4s} {'Sig':>4s}")
    log.info(f"  {'─'*18}   {'─'*23}   {'─'*5}  {'─'*6}  {'─'*3}  {'─'*3}")

    results = []
    for fomc_label, fomc_col in fomc_cols:
        for cpi_label, cpi_col in cpi_cols:
            if fomc_col not in active.columns or cpi_col not in active.columns:
                continue
            valid = active.dropna(subset=[fomc_col, cpi_col])
            if len(valid) < 10:
                continue

            rho, p = stats.spearmanr(valid[fomc_col], valid[cpi_col])
            sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
            log.info(f"  {fomc_label:<20s} × {cpi_label:<25s} → {rho:+.4f}  {p:.4f}  {len(valid):3d}  {sig}")

            results.append({
                "fomc_variant": fomc_label,
                "cpi_variant": cpi_label,
                "rho": rho, "p": p, "n": len(valid), "sig": sig,
            })

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 70)
    log.info("CPI INTRADAY RETURN BUILDER")
    log.info("=" * 70)

    dates = load_cpi_dates()

    # Download
    log.info(f"\n  Downloading 1h bars for {len(dates)} CPI dates...")
    download_all(dates)

    # Build returns
    cpi_intra = build_returns(dates)

    # Save
    cpi_intra.to_csv("cpi_intraday_returns.csv", index=False)
    log.info(f"\n  Saved → cpi_intraday_returns.csv")

    # Signal test
    results = test_signal(cpi_intra)
    if results is not None and len(results) > 0:
        results.to_csv("cpi_intraday_signal_results.csv", index=False)
        log.info(f"  Saved → cpi_intraday_signal_results.csv")

    log.info("\n" + "=" * 70)
    log.info("DONE")
    log.info("=" * 70)


if __name__ == "__main__":
    main()