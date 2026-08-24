"""
download_multi_asset.py
========================
Run this LOCALLY to download multi-asset returns for all event days.
Requires: pip install yfinance pandas

OUTPUT: multi_asset_returns.csv
  Columns: date, XLF_return, KRE_return, SPY_return, TLT_return
  (open-to-close % return on each event day)
"""
import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path

EVENT_DATES_FILE = "documents_with_consensus.csv"  # same folder
TICKERS = {
    "XLF": "XLF",        # SPDR Financial Select Sector
    "KRE": "KRE",        # SPDR Regional Banking ETF  
    "SPY": "SPY",        # S&P 500 ETF
    "TLT": "TLT",        # 20+ Year Treasury Bond ETF
}

def main():
    df = pd.read_csv(EVENT_DATES_FILE)
    df["date"] = pd.to_datetime(df["date"])
    event_dates = sorted(df["date"].dt.date.unique())
    
    print(f"Event dates: {len(event_dates)}")
    print(f"Range: {min(event_dates)} → {max(event_dates)}")
    
    # Download daily OHLC for all tickers
    start = str(min(event_dates) - pd.Timedelta(days=5))
    end   = str(max(event_dates) + pd.Timedelta(days=2))
    
    returns = {}
    for label, ticker in TICKERS.items():
        print(f"Downloading {ticker}...")
        try:
            data = yf.download(ticker, start=start, end=end, progress=False)
            # Open-to-close return
            data["oc_return"] = (data["Close"] - data["Open"]) / data["Open"] * 100
            data.index = pd.to_datetime(data.index).date
            returns[label] = data["oc_return"]
            print(f"  {ticker}: {len(data)} trading days")
        except Exception as e:
            print(f"  {ticker} failed: {e}")
            returns[label] = pd.Series(dtype=float)
    
    # Build event-day returns table
    rows = []
    for dt in event_dates:
        row = {"date": str(dt)}
        for label, series in returns.items():
            row[f"{label}_return"] = series.get(dt, np.nan)
        rows.append(row)
    
    out = pd.DataFrame(rows)
    out.to_csv("multi_asset_returns.csv", index=False)
    print(f"\nSaved: multi_asset_returns.csv ({len(out)} rows)")
    print("\nPreview:")
    print(out.dropna().head(5).to_string())

if __name__ == "__main__":
    main()