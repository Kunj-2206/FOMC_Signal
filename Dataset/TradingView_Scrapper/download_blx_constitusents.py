"""
download_bkx_constituents.py
=============================
Run this LOCALLY. Downloads individual bank stock returns for all
BKX (KBW Bank Index) constituents plus the 2-year Treasury yield.

REQUIRES: pip install yfinance pandas

OUTPUT: bkx_constituent_returns.csv
  - Open-to-close returns for each bank on every event day
  - Daily closes for 2018-2020 (for rate beta estimation)
  - 2yr Treasury yield (DGS2 proxy via ^IRX)

Then upload bkx_constituent_returns.csv to Claude.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path

# 20 BKX constituents (as of 2021-2024 active period)
CONSTITUENTS = [
    "JPM","BAC","WFC","C","GS","MS",   # Money-center / universal banks
    "USB","PNC","TFC","COF","KEY","RF", # Large regionals
    "HBAN","MTB","CFG","FITB","ZION",  # Mid regionals
    "CMA","WAL","FHN",                 # Smaller regionals
]

# 2-year Treasury proxy (^IRX = 13-week, use as rate sensitivity proxy)
# For proper DGS2 download: use FRED CSV (fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2)
RATE_PROXY = "^IRX"

EVENT_FILE = "documents_with_consensus.csv"


def download_bank(ticker, start, end):
    """Download open-to-close return series for one bank."""
    try:
        data = yf.download(ticker, start=start, end=end,
                           progress=False, auto_adjust=True)
        if data.empty:
            print(f"  {ticker}: EMPTY")
            return pd.Series(dtype=float, name=ticker)

        # Handle yfinance MultiIndex columns (e.g. ('Close','JPM'))
        if isinstance(data.columns, pd.MultiIndex):
            # Flatten: pick first ticker level
            data.columns = [col[0] for col in data.columns]

        close = data["Close"]
        open_ = data["Open"]

        # If still DataFrame (multiple tickers), take first column
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
            open_ = open_.iloc[:, 0]

        oc = (close - open_) / open_ * 100
        oc = oc.dropna()
        oc.index = pd.to_datetime(oc.index).date
        oc.name  = ticker
        print(f"  {ticker}: {len(oc)} days  "
              f"({min(oc.index)} → {max(oc.index)})")
        return oc
    except Exception as e:
        print(f"  {ticker}: FAILED — {e}")
        return pd.Series(dtype=float, name=ticker)


def main():
    # Load event dates
    df = pd.read_csv(EVENT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    event_dates = set(df["date"].dt.date.tolist())
    print(f"Event dates: {len(event_dates)}")

    # Date ranges
    start_beta  = "2018-01-01"   # for rate beta estimation
    end_beta    = "2020-12-31"
    start_sig   = "2018-01-01"   # for signal analysis
    end_sig     = "2025-01-01"

    print(f"\nDownloading {len(CONSTITUENTS)} bank stocks ({start_sig} → {end_sig})...")
    all_series = {}

    for ticker in CONSTITUENTS:
        s = download_bank(ticker, start_sig, end_sig)
        if not s.empty:
            all_series[ticker] = s

    # Download rate proxy
    print(f"\nDownloading rate proxy ({RATE_PROXY})...")
    rate = download_bank(RATE_PROXY, start_sig, end_sig)
    if not rate.empty:
        all_series["RATE_PROXY"] = rate

    # Combine into one DataFrame — use concat to handle misaligned indices
    series_list = [s for s in all_series.values() if isinstance(s, pd.Series) and len(s) > 10]
    if not series_list:
        print("ERROR: No data downloaded. Check internet connection.")
        return
    df_all = pd.concat(series_list, axis=1)
    df_all.index = pd.to_datetime(df_all.index)
    df_all.index.name = "date"
    df_all = df_all.sort_index()

    # Save 1: event-day returns only
    event_mask = df_all.index.date
    event_df   = df_all[pd.Series(event_mask).isin(event_dates).values]
    event_df.to_csv("bkx_constituent_returns.csv")
    print(f"\nSaved: bkx_constituent_returns.csv  ({len(event_df)} event days)")

    # Save 2: daily data 2018-2020 for beta estimation
    beta_df = df_all[(df_all.index >= start_beta) & (df_all.index <= end_beta)]
    beta_df.to_csv("bkx_daily_2018_2020.csv")
    print(f"Saved: bkx_daily_2018_2020.csv      ({len(beta_df)} trading days)")

    # Summary
    print(f"\nTickers downloaded: {[c for c in CONSTITUENTS if c in df_all.columns]}")
    missing = [c for c in CONSTITUENTS if c not in df_all.columns]
    if missing:
        print(f"Missing: {missing}")

    print("\nNext: upload BOTH files to Claude:")
    print("  bkx_constituent_returns.csv")
    print("  bkx_daily_2018_2020.csv")


if __name__ == "__main__":
    main()