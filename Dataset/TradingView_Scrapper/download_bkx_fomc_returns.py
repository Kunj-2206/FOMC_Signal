"""
download_bkx_fomc_returns.py
=============================
Run LOCALLY. Downloads BKX (^BKX) open-to-close returns for every
FOMC meeting date in fomc_statements_2008_2017.csv.

Also re-downloads multi_asset_returns.csv INCLUDING the 2008-2017
FOMC dates (which were missing from the first run).

REQUIRES: pip install yfinance pandas
INPUT:  fomc_statements_2008_2017.csv  (same folder)
OUTPUT: fomc_statements_2008_2017_with_returns.csv
        multi_asset_returns_full.csv   (all event dates + FOMC 2008-2017)
"""

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path

TICKERS = {
    "BKX": "^BKX",
    "XLF": "XLF",
    "KRE": "KRE",
    "SPY": "SPY",
    "TLT": "TLT",
}

EVENT_FILES = [
    "documents_with_consensus.csv",   # existing events
    "fomc_statements_2008_2017.csv",  # new FOMC events
]


def get_oc_returns(ticker_symbol, start, end):
    """Download daily open-to-close returns for a ticker."""
    data = yf.download(ticker_symbol, start=start, end=end,
                       progress=False, auto_adjust=True)
    if data.empty:
        print(f"  WARNING: {ticker_symbol} returned no data")
        return pd.Series(dtype=float)
    data["oc_return"] = (data["Close"] - data["Open"]) / data["Open"] * 100
    data.index = pd.to_datetime(data.index).date
    return data["oc_return"]


def main():
    # Collect all event dates
    all_dates = set()
    for f in EVENT_FILES:
        if Path(f).exists():
            df = pd.read_csv(f)
            df["date"] = pd.to_datetime(df["date"])
            all_dates.update(df["date"].dt.date.tolist())
            print(f"  {f}: {len(df)} rows, {len(df['date'].dt.date.unique())} unique dates")
        else:
            print(f"  MISSING: {f}")

    event_dates = sorted(all_dates)
    start = str(min(event_dates) - pd.Timedelta(days=5))
    end   = str(max(event_dates) + pd.Timedelta(days=3))
    print(f"\nTotal event dates: {len(event_dates)}")
    print(f"Download range:    {start} → {end}\n")

    # Download all tickers
    price_data = {}
    for label, symbol in TICKERS.items():
        print(f"Downloading {symbol} ({label})...")
        try:
            series = get_oc_returns(symbol, start, end)
            price_data[label] = series
            print(f"  OK: {len(series)} trading days")
        except Exception as e:
            print(f"  FAILED: {e}")
            price_data[label] = pd.Series(dtype=float)

    # Build full multi-asset table
    rows = []
    for dt in event_dates:
        row = {"date": str(dt)}
        for label, series in price_data.items():
            val = series.get(dt, np.nan)
            row[f"{label}_return"] = round(float(val), 4) if not np.isnan(val) else np.nan
        rows.append(row)

    full_ma = pd.DataFrame(rows)
    full_ma.to_csv("multi_asset_returns_full.csv", index=False)
    print(f"\nSaved: multi_asset_returns_full.csv ({len(full_ma)} rows)")

    # Build FOMC 2008-2017 with returns
    fomc = pd.read_csv("fomc_statements_2008_2017.csv")
    fomc["date_dt"] = pd.to_datetime(fomc["date"]).dt.date
    fomc["bkx_return"] = fomc["date_dt"].map(price_data.get("BKX", pd.Series()))
    fomc["xlf_return"] = fomc["date_dt"].map(price_data.get("XLF", pd.Series()))
    fomc.drop(columns=["date_dt"], inplace=True)
    fomc.to_csv("fomc_statements_2008_2017_with_returns.csv", index=False)

    n_bkx = fomc["bkx_return"].notna().sum()
    print(f"Saved: fomc_statements_2008_2017_with_returns.csv")
    print(f"  BKX returns filled: {n_bkx}/{len(fomc)}")
    if n_bkx < len(fomc) * 0.8:
        print("  WARNING: Many BKX dates missing. ^BKX may have limited history.")
        print("  XLF_return is a strong proxy (ρ=0.856 vs BKX on FOMC days).")

    print("\nNext: upload BOTH files to Claude:")
    print("  fomc_statements_2008_2017_with_returns.csv")
    print("  multi_asset_returns_full.csv")


if __name__ == "__main__":
    main()