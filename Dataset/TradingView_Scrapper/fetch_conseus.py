"""
fetch_consensus.py  (v2 — FRED CSVs only)
==========================================
Downloads SPF + Cleveland Fed consensus forecasts from FRED
and computes TRUE surprise = actual - consensus for each release.

=== DOWNLOAD THESE THREE FILES FIRST ===

Paste each URL directly into your browser — no login needed.

  FILE 1: expinf1yr.csv
    URL: https://fred.stlouisfed.org/graph/fredgraph.csv?id=EXPINF1YR
    What: Cleveland Fed 1-year CPI inflation expectation (monthly, 1982–present)
    Columns: DATE, EXPINF1YR

  FILE 2: emppro.csv
    URL: https://fred.stlouisfed.org/graph/fredgraph.csv?id=EMPPRO
    What: SPF median forecast of nonfarm employment level (quarterly, 1968–present)
    Columns: DATE, EMPPRO

  FILE 3: payems.csv  (you already have this ✓)
    URL: https://fred.stlouisfed.org/graph/fredgraph.csv?id=PAYEMS
    What: Actual nonfarm payroll employment level (monthly)
    Columns: DATE, PAYEMS

NOTE on the Cleveland file you already downloaded:
  Your file had "10 year Expected Inflation" → that's the 10-year model.
  We need the 1-year version. The EXPINF1YR URL above is the correct one.
  Discard the old file and use EXPINF1YR.csv instead.

=== HOW THE SURPRISE IS COMPUTED ===

CPI:
  consensus_cpi = EXPINF1YR from the month BEFORE the CPI release
  true_surprise_cpi = actual_yoy_cpi - consensus_cpi
  (positive = inflation higher than expected = hawkish shock)

NFP:
  consensus_level = EMPPRO quarterly forecast for the data quarter
  consensus_change = (EMPPRO - PAYEMS[start_of_quarter]) / 3
  true_surprise_nfp = actual_monthly_change - consensus_change
  (positive = more jobs than expected = hawkish shock)

=== RUN ===

  pip install pandas openpyxl
  python fetch_consensus.py
"""

import sys
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── File names (must be in the same folder as this script) ───────────────────
TRAINING_FILE   = "training_dataset.csv"
EXPINF_FILE     = "EXPINF1YR.csv"    # Cleveland Fed 1-year CPI expectation
EMPPRO_FILE     = "EMPPRO.csv"       # SPF NFP level forecast
PAYEMS_FILE     = "PAYEMS.csv"       # Actual NFP level (from FRED)
OUTPUT_FILE     = "documents_with_consensus.csv"


# ─── LOADERS ──────────────────────────────────────────────────────────────────

def load_expinf(path: str) -> pd.DataFrame:
    """
    Loads Cleveland Fed 1-year CPI inflation expectation from FRED CSV.
    Columns: DATE, EXPINF1YR
    Values:  percent, e.g. 2.5 means 2.5% expected inflation
    """
    log.info(f"Loading CPI expectations: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # Rename to standard
    date_col = next(c for c in df.columns if "DATE" in c.upper())
    val_col  = next(c for c in df.columns if c.upper() != "DATE")

    df = df.rename(columns={date_col: "date", val_col: "cpi_consensus_1yr"})
    df["date"] = pd.to_datetime(df["date"])
    df["cpi_consensus_1yr"] = pd.to_numeric(df["cpi_consensus_1yr"], errors="coerce")
    df = df.dropna().sort_values("date").reset_index(drop=True)

    # FRED marks missing values as "." — already handled by to_numeric coerce above
    median_val = df["cpi_consensus_1yr"].median()
    if median_val < 0.5:
        # Stored as decimal (0.025) not percent (2.5) — convert
        log.info("  Converting decimal to percent (×100)")
        df["cpi_consensus_1yr"] *= 100

    log.info(f"  {len(df)} monthly CPI expectations "
             f"({df['date'].dt.year.min()}–{df['date'].dt.year.max()})")
    log.info(f"  Range: {df['cpi_consensus_1yr'].min():.2f}% – "
             f"{df['cpi_consensus_1yr'].max():.2f}%")
    return df


def load_emppro(path: str) -> pd.DataFrame:
    """
    Loads SPF median employment level forecast from FRED CSV.
    Columns: DATE, EMPPRO
    Values:  thousands of employees, e.g. 155000 = 155 million jobs
    Frequency: quarterly (DATE = first day of the quarter)
    """
    log.info(f"Loading SPF employment forecast: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    date_col = next(c for c in df.columns if "DATE" in c.upper())
    val_col  = next(c for c in df.columns if c.upper() != "DATE")

    df = df.rename(columns={date_col: "date", val_col: "emppro"})
    df["date"]   = pd.to_datetime(df["date"])
    df["emppro"] = pd.to_numeric(df["emppro"], errors="coerce")
    df = df.dropna().sort_values("date").reset_index(drop=True)

    log.info(f"  {len(df)} quarterly SPF employment forecasts "
             f"({df['date'].dt.year.min()}–{df['date'].dt.year.max()})")
    return df


def load_payems(path: str) -> pd.DataFrame:
    """
    Loads actual monthly PAYEMS level from FRED CSV.
    Columns: DATE, PAYEMS
    Values:  thousands of employees
    """
    log.info(f"Loading actual PAYEMS: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    date_col = next(c for c in df.columns if "DATE" in c.upper())
    val_col  = next(c for c in df.columns if c.upper() != "DATE")

    df = df.rename(columns={date_col: "date", val_col: "payems"})
    df["date"]   = pd.to_datetime(df["date"])
    df["payems"] = pd.to_numeric(df["payems"], errors="coerce")
    df = df.dropna().sort_values("date").reset_index(drop=True)

    log.info(f"  {len(df)} monthly PAYEMS observations "
             f"({df['date'].dt.year.min()}–{df['date'].dt.year.max()})")
    return df


# ─── SURPRISE COMPUTATION ─────────────────────────────────────────────────────

def get_cpi_consensus(release_date: pd.Timestamp,
                      expinf: pd.DataFrame) -> float | None:
    """
    Returns the 1-year CPI inflation expectation available BEFORE
    the given CPI release date.

    We use the expectation from the month PRIOR to the release
    (it was published before the release date, so no lookahead).
    """
    cutoff = release_date - pd.DateOffset(months=1)
    avail  = expinf[expinf["date"] <= cutoff + pd.Timedelta(days=31)]
    if avail.empty:
        return None
    val = float(avail.iloc[-1]["cpi_consensus_1yr"])
    return round(val, 4) if not np.isnan(val) else None


def get_nfp_consensus(release_date: pd.Timestamp,
                      emppro: pd.DataFrame,
                      payems: pd.DataFrame) -> float | None:
    """
    Returns the consensus NFP monthly change forecast for the given release.

    Method:
      NFP released in month M covers data from month M-1.
      The data quarter is the quarter containing month M-1.

      SPF forecasts employment level at the END of each quarter.
      We find the SPF forecast that was published BEFORE the data quarter
      (use the PRIOR quarter's forecast to avoid any lookahead).

      consensus_change = (EMPPRO_forecast - PAYEMS_quarter_start) / 3

    Where PAYEMS_quarter_start = actual employment at the START of the data quarter.
    """
    release_date = pd.Timestamp(release_date)
    data_month   = release_date.month - 1
    data_year    = release_date.year
    if data_month == 0:
        data_month = 12
        data_year  -= 1

    # Quarter containing the data month
    data_q = (data_month - 1) // 3 + 1  # 1, 2, 3, or 4

    # SPF is released mid-quarter — use prior quarter's forecast to be safe
    forecast_q = data_q - 1
    forecast_y = data_year
    if forecast_q == 0:
        forecast_q = 4
        forecast_y -= 1

    # SPF quarter start date on FRED = first day of that quarter
    q_start_month = (forecast_q - 1) * 3 + 1
    spf_date = pd.Timestamp(forecast_y, q_start_month, 1)

    # Find the closest EMPPRO entry at or before spf_date
    avail_spf = emppro[emppro["date"] <= spf_date + pd.Timedelta(days=95)]
    if avail_spf.empty:
        return None
    emppro_level = float(avail_spf.iloc[-1]["emppro"])
    if np.isnan(emppro_level) or emppro_level <= 0:
        return None

    # PAYEMS at start of the data quarter (the baseline for the forecast)
    quarter_start_month = (data_q - 1) * 3 + 1
    quarter_start_date  = pd.Timestamp(data_year, quarter_start_month, 1)
    prior_month_date    = quarter_start_date - pd.DateOffset(months=1)

    avail_pay = payems[payems["date"] <= prior_month_date + pd.Timedelta(days=31)]
    if avail_pay.empty:
        return None
    payems_base = float(avail_pay.iloc[-1]["payems"])
    if np.isnan(payems_base) or payems_base <= 0:
        return None

    # Implied consensus monthly change
    consensus_change = (emppro_level - payems_base) / 3
    return round(consensus_change, 1)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 65)
    log.info("Consensus Data Fetcher — FRED CSVs")
    log.info("=" * 65)

    # ── Check files ───────────────────────────────────────────────────────────
    # EMPPRO is optional — falls back to trailing 3-month average if missing
    required = [TRAINING_FILE, EXPINF_FILE, PAYEMS_FILE]
    missing  = [f for f in required if not Path(f).exists()]
    if missing:
        log.error("\nMissing required files:")
        for f in missing:
            log.error(f"  {f}")
        log.error("  expinf1yr.csv → https://fred.stlouisfed.org/graph/fredgraph.csv?id=EXPINF1YR")
        log.error("  payems.csv    → https://fred.stlouisfed.org/graph/fredgraph.csv?id=PAYEMS")
        sys.exit(1)
    has_emppro = Path(EMPPRO_FILE).exists()
    if not has_emppro:
        log.warning("emppro.csv not found — NFP will use trailing 3-month average as consensus")
        log.warning("  Try these FRED URLs to get SPF employment forecast:")
        log.warning("  https://fred.stlouisfed.org/graph/fredgraph.csv?id=EMPPRO")
        log.warning("  https://fred.stlouisfed.org/graph/fredgraph.csv?id=PAYEMPRO")

    # ── Load ──────────────────────────────────────────────────────────────────
    log.info("\n[1/4] Loading data...")
    df_train = pd.read_csv(TRAINING_FILE)
    expinf = load_expinf(EXPINF_FILE)
    payems = load_payems(PAYEMS_FILE)
    emppro = load_emppro(EMPPRO_FILE) if has_emppro else pd.DataFrame()

    # ── Reconstruct doc-level dataset ────────────────────────────────────────
    log.info("\n[2/4] Reconstructing document-level dataset...")
    docs = df_train.groupby("doc_id").agg({
        "date":           "first",
        "event_type":     "first",
        "report_period":  "first",
        "split":          "first",
        "headline_value": "first",
        "surprise":       "first",
        "avg_return_pct": "first",
        "confound_flag":  "first",
        "is_emergency":   "first",
    }).reset_index()
    docs["date"] = pd.to_datetime(docs["date"])
    log.info(f"  {len(docs)} documents")

    # ── Compute true surprises ────────────────────────────────────────────────
    log.info("\n[3/4] Computing true surprises...")

    docs["consensus_cpi"]      = np.nan
    docs["consensus_nfp"]      = np.nan
    docs["true_surprise_cpi"]  = np.nan
    docs["true_surprise_nfp"]  = np.nan

    n_cpi_ok = n_nfp_ok = 0

    for idx, row in docs.iterrows():
        etype = row["event_type"]

        if etype == "CPI" and not pd.isna(row["headline_value"]):
            cons = get_cpi_consensus(row["date"], expinf)
            if cons is not None:
                docs.at[idx, "consensus_cpi"]     = cons
                docs.at[idx, "true_surprise_cpi"] = round(float(row["headline_value"]) - cons, 4)
                n_cpi_ok += 1

        elif etype == "NFP" and not pd.isna(row["headline_value"]):
            if not emppro.empty:
                cons = get_nfp_consensus(row["date"], emppro, payems)
            else:
                # Trailing 3-month average of prior NFP prints (proxy for consensus)
                prior_nfp = docs[
                    (docs["event_type"] == "NFP") & (docs["date"] < row["date"])
                ]["headline_value"].dropna()
                cons = float(prior_nfp.tail(3).mean()) if len(prior_nfp) >= 2 else None
            if cons is not None:
                docs.at[idx, "consensus_nfp"]     = round(float(cons), 1)
                docs.at[idx, "true_surprise_nfp"] = round(float(row["headline_value"]) - float(cons), 4)
                n_nfp_ok += 1

    total_cpi = (docs["event_type"] == "CPI").sum()
    total_nfp = (docs["event_type"] == "NFP").sum()
    log.info(f"  CPI true surprise: {n_cpi_ok}/{total_cpi} computed")
    log.info(f"  NFP true surprise: {n_nfp_ok}/{total_nfp} computed")

    # ── Validate signal quality ───────────────────────────────────────────────
    log.info("\n[4/4] Validating signal quality...")

    from scipy import stats

    log.info("\n  Spearman rho vs bank returns (higher = better signal):")
    log.info(f"  {'Feature':<35} {'rho':>8}  {'p':>8}  {'n':>5}  {'sig'}")
    log.info("  " + "-"*65)

    checks = [
        ("old surprise CPI (vs prior month)", "surprise",         "CPI"),
        ("old surprise NFP (vs prior month)", "surprise",         "NFP"),
        ("TRUE surprise CPI (vs Cleveland)",  "true_surprise_cpi","CPI"),
        ("TRUE surprise NFP (vs SPF)",        "true_surprise_nfp","NFP"),
    ]

    for label, col, etype in checks:
        sub = docs[docs["event_type"] == etype].dropna(subset=[col, "avg_return_pct"])
        if len(sub) < 10:
            continue
        rho, p = stats.spearmanr(sub[col], sub["avg_return_pct"])
        sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
        log.info(f"  {label:<35} {rho:>+8.4f}  {p:>8.4f}  {len(sub):>5}  {sig}")

    # ── Save ──────────────────────────────────────────────────────────────────
    docs.to_csv(OUTPUT_FILE, index=False)
    log.info(f"\n✓ Saved → {OUTPUT_FILE}  ({len(docs)} documents)")

    log.info("\n" + "=" * 65)
    log.info("NEXT: python multimodal_regression.py")
    log.info("=" * 65)

    return docs


if __name__ == "__main__":
    main()