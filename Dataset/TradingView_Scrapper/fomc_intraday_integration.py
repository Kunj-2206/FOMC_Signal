"""
FOMC Intraday Integration — Signal Re-test
============================================
Merges intraday FOMC returns into the existing pipeline and re-runs
the Paper 1 cross-event momentum signal.

DO NOT rename fomc_intraday_returns.csv to fomc_dataset.csv.
The column structures are different. This script handles the mapping.

What this script does:
  1. Loads documents_with_consensus.csv (your main pipeline dataset)
  2. Loads fomc_intraday_returns.csv (your new intraday data)
  3. Replaces daily FOMC returns with intraday event-window returns
  4. Re-runs Spearman FOMC→CPI and FOMC→NFP for each variant:
       - Daily (original baseline)
       - Tight 1h (13:00→14:00)
       - Extended 2h (13:00→15:00)  [if you ran both windows]
       - Raw, Abnormal, Cap-weighted for each
  5. Produces a publication-ready robustness table
  6. Saves updated documents_with_intraday.csv for downstream use

USAGE:
  # Make sure these files are in the same directory:
  #   documents_with_consensus.csv   (from your existing pipeline)
  #   fomc_dataset.csv               (original daily — for comparison)
  #   fomc_intraday_returns.csv      (from fomc_intraday_v3.py --window tight)
  #
  # Optionally also:
  #   fomc_intraday_returns_extended.csv  (from --window extended)

  python fomc_intraday_integration.py

OUTPUT:
  documents_with_intraday.csv        — pipeline dataset with intraday FOMC returns
  intraday_signal_comparison.txt     — robustness table
  intraday_signal_comparison.png     — visual comparison

Author: Kunj
"""

import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ─── CONFIG ───────────────────────────────────────────────────────────────────

# Files — adjust paths if needed
CONSENSUS_FILE = "documents_with_consensus.csv"
DAILY_FILE     = "fomc_dataset.csv"
INTRADAY_FILE  = "fomc_intraday_returns.csv"
EXTENDED_FILE  = "fomc_intraday_returns_extended.csv"  # optional

OUTPUT_CSV     = "documents_with_intraday.csv"
OUTPUT_REPORT  = "intraday_signal_comparison.txt"
OUTPUT_PLOT    = "intraday_signal_comparison.png"


# ─── DATA LOADING ─────────────────────────────────────────────────────────────

def load_all():
    """Load all required datasets."""
    log.info("Loading datasets...")

    # Main pipeline dataset (all CPI, NFP, FOMC events)
    df = pd.read_csv(CONSENSUS_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    log.info(f"  {CONSENSUS_FILE}: {len(df)} rows  "
             f"({(df['event_type']=='FOMC').sum()} FOMC, "
             f"{(df['event_type']=='CPI').sum()} CPI, "
             f"{(df['event_type']=='NFP').sum()} NFP)")

    # Original daily FOMC returns (for comparison)
    daily = pd.read_csv(DAILY_FILE)
    daily["date"] = pd.to_datetime(daily["date"])
    log.info(f"  {DAILY_FILE}: {len(daily)} rows (daily close-to-close)")

    # Intraday tight window
    intraday = pd.read_csv(INTRADAY_FILE)
    intraday["date"] = pd.to_datetime(intraday["date"])
    n_good = (intraday["data_resolution"] != "no_data").sum()
    log.info(f"  {INTRADAY_FILE}: {len(intraday)} rows ({n_good} with intraday data)")

    # Extended window (optional)
    extended = None
    if Path(EXTENDED_FILE).exists():
        extended = pd.read_csv(EXTENDED_FILE)
        extended["date"] = pd.to_datetime(extended["date"])
        n_good_ext = (extended["data_resolution"] != "no_data").sum()
        log.info(f"  {EXTENDED_FILE}: {len(extended)} rows ({n_good_ext} with data)")
    else:
        log.info(f"  {EXTENDED_FILE}: not found (skipping extended window)")

    return df, daily, intraday, extended


# ─── MERGE INTRADAY INTO PIPELINE ────────────────────────────────────────────

def merge_intraday_returns(df: pd.DataFrame, intraday: pd.DataFrame,
                            daily: pd.DataFrame, extended: pd.DataFrame | None
                            ) -> pd.DataFrame:
    """
    Add intraday FOMC return columns to the main pipeline dataset.

    For FOMC events: replaces avg_return_pct with intraday version.
    For CPI/NFP events: keeps existing returns (these are from BLS scraper).

    New columns added:
      fomc_return_daily     — original daily close-to-close (for comparison)
      fomc_return_tight     — 1h tight window (13:00→14:00)
      fomc_return_extended  — 2h extended window (13:00→15:00)
      fomc_abnormal_tight   — tight window abnormal (bank - SPY)
      fomc_capwt_tight      — tight window cap-weighted
      fomc_abnormal_capwt_tight — tight window abnormal cap-weighted
    """
    log.info("\nMerging intraday returns into pipeline...")

    # Build FOMC return lookup from daily
    daily_lookup = daily.set_index("date")["avg_return_pct"].to_dict()

    # Build FOMC return lookup from intraday tight
    tight_cols = {
        "avg_return_pct":         "fomc_return_tight",
        "avg_abnormal_pct":       "fomc_abnormal_tight",
        "avg_return_capwt_pct":   "fomc_capwt_tight",
        "avg_abnormal_capwt_pct": "fomc_abnormal_capwt_tight",
        "SPY_return":             "fomc_spy_return_tight",
    }
    tight_lookup = {}
    for _, row in intraday.iterrows():
        d = row["date"]
        tight_lookup[d] = {new: row.get(old) for old, new in tight_cols.items()}

    # Build extended lookup
    ext_lookup = {}
    if extended is not None:
        ext_cols = {
            "avg_return_pct":         "fomc_return_extended",
            "avg_abnormal_pct":       "fomc_abnormal_extended",
            "avg_return_capwt_pct":   "fomc_capwt_extended",
            "avg_abnormal_capwt_pct": "fomc_abnormal_capwt_extended",
        }
        for _, row in extended.iterrows():
            d = row["date"]
            ext_lookup[d] = {new: row.get(old) for old, new in ext_cols.items()}

    # Add columns to main dataset — for each CPI/NFP event, attach the
    # PRIOR FOMC's returns (this is the cross-event signal)
    fomc_dates = df[df["event_type"] == "FOMC"]["date"].sort_values().values

    new_cols = [
        "prior_fomc_daily", "prior_fomc_tight", "prior_fomc_extended",
        "prior_fomc_abnormal_tight", "prior_fomc_capwt_tight",
        "prior_fomc_abnormal_capwt_tight",
        "prior_fomc_abnormal_extended", "prior_fomc_capwt_extended",
        "prior_fomc_abnormal_capwt_extended",
    ]
    for col in new_cols:
        df[col] = np.nan

    for idx, row in df.iterrows():
        if row["event_type"] == "FOMC":
            continue

        # Find most recent FOMC before this event
        prior = fomc_dates[fomc_dates < row["date"]]
        if len(prior) == 0:
            continue
        prior_date = pd.Timestamp(prior[-1])

        # Daily
        if prior_date in daily_lookup:
            df.at[idx, "prior_fomc_daily"] = daily_lookup[prior_date]

        # Tight
        if prior_date in tight_lookup:
            vals = tight_lookup[prior_date]
            df.at[idx, "prior_fomc_tight"] = vals.get("fomc_return_tight")
            df.at[idx, "prior_fomc_abnormal_tight"] = vals.get("fomc_abnormal_tight")
            df.at[idx, "prior_fomc_capwt_tight"] = vals.get("fomc_capwt_tight")
            df.at[idx, "prior_fomc_abnormal_capwt_tight"] = vals.get("fomc_abnormal_capwt_tight")

        # Extended
        if prior_date in ext_lookup:
            vals = ext_lookup[prior_date]
            df.at[idx, "prior_fomc_extended"] = vals.get("fomc_return_extended")
            df.at[idx, "prior_fomc_abnormal_extended"] = vals.get("fomc_abnormal_extended")
            df.at[idx, "prior_fomc_capwt_extended"] = vals.get("fomc_capwt_extended")
            df.at[idx, "prior_fomc_abnormal_capwt_extended"] = vals.get("fomc_abnormal_capwt_extended")

    # Report coverage
    for col in ["prior_fomc_daily", "prior_fomc_tight", "prior_fomc_extended"]:
        macro = df[df["event_type"].isin(["CPI", "NFP"])]
        n_filled = macro[col].notna().sum()
        log.info(f"  {col}: {n_filled}/{len(macro)} macro events filled")

    return df


# ─── SIGNAL RE-TEST ──────────────────────────────────────────────────────────

def run_signal_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Re-run Spearman FOMC→CPI and FOMC→NFP for every return variant.

    Tests:
      - Full period (2018-2026)
      - Active period (2021+)
      - Peak signal (2022-2023)

    Returns DataFrame of results for the robustness table.
    """
    log.info("\n" + "=" * 70)
    log.info("CROSS-EVENT SIGNAL RE-TEST: Daily vs Intraday")
    log.info("=" * 70)

    # Define all signal variants to test
    variants = [
        ("Daily (original)",      "prior_fomc_daily"),
        ("Tight 1h (raw)",        "prior_fomc_tight"),
        ("Tight 1h (abnormal)",   "prior_fomc_abnormal_tight"),
        ("Tight 1h (cap-wt)",     "prior_fomc_capwt_tight"),
        ("Tight 1h (abn+capwt)",  "prior_fomc_abnormal_capwt_tight"),
    ]

    # Add extended if available
    if "prior_fomc_extended" in df.columns and df["prior_fomc_extended"].notna().any():
        variants += [
            ("Extended 2h (raw)",       "prior_fomc_extended"),
            ("Extended 2h (abnormal)",  "prior_fomc_abnormal_extended"),
            ("Extended 2h (cap-wt)",    "prior_fomc_capwt_extended"),
            ("Extended 2h (abn+capwt)", "prior_fomc_abnormal_capwt_extended"),
        ]

    # Define periods
    periods = [
        ("Full (2018-2026)", None, None),
        ("Active (2021+)",   2021, None),
        ("Peak (2022-2023)", 2022, 2023),
    ]

    results = []

    for etype in ["CPI", "NFP"]:
        macro = df[df["event_type"] == etype].copy()

        for period_name, yr_start, yr_end in periods:
            sub = macro.copy()
            if yr_start:
                sub = sub[sub["year"] >= yr_start]
            if yr_end:
                sub = sub[sub["year"] <= yr_end]

            for variant_name, col in variants:
                if col not in sub.columns:
                    continue

                valid = sub.dropna(subset=[col, "avg_return_pct"])
                if len(valid) < 8:
                    continue

                rho, p = stats.spearmanr(valid[col], valid["avg_return_pct"])

                # Bootstrap 95% CI
                boot_rhos = []
                rng = np.random.default_rng(42)
                for _ in range(2000):
                    idx = rng.integers(0, len(valid), len(valid))
                    br, _ = stats.spearmanr(valid[col].iloc[idx], valid["avg_return_pct"].iloc[idx])
                    boot_rhos.append(br)
                ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])

                sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""

                results.append({
                    "event": etype,
                    "period": period_name,
                    "variant": variant_name,
                    "column": col,
                    "rho": rho,
                    "p": p,
                    "n": len(valid),
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "sig": sig,
                })

                log.info(f"  {etype} {period_name:20s} {variant_name:25s}: "
                         f"ρ={rho:+.4f}  p={p:.4f}  n={len(valid):3d}  "
                         f"CI=[{ci_lo:+.3f},{ci_hi:+.3f}]  {sig}")

        log.info("")

    return pd.DataFrame(results)


# ─── COMPARISON PLOT ──────────────────────────────────────────────────────────

def plot_comparison(results: pd.DataFrame, output_path: str):
    """Bar chart comparing rho across daily / tight / extended for active period."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Cross-Event Signal: Daily vs Intraday Event Windows\n"
                 "Active Period (2021+)", fontsize=12, fontweight="bold")

    colors = {
        "Daily (original)":     "#8B8680",
        "Tight 1h (raw)":       "#D4A847",
        "Tight 1h (abnormal)":  "#0F6E56",
        "Tight 1h (cap-wt)":    "#1A3A5C",
        "Tight 1h (abn+capwt)": "#D85A30",
        "Extended 2h (raw)":    "#CC79A7",
    }

    for ax, etype in zip(axes, ["CPI", "NFP"]):
        sub = results[(results["event"] == etype) &
                      (results["period"] == "Active (2021+)")]

        # Keep only the most interesting variants
        keep = ["Daily (original)", "Tight 1h (raw)", "Tight 1h (abnormal)",
                "Tight 1h (cap-wt)", "Extended 2h (raw)"]
        sub = sub[sub["variant"].isin(keep)]

        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        x = range(len(sub))
        bar_colors = [colors.get(v, "#999999") for v in sub["variant"]]

        bars = ax.bar(x, sub["rho"], color=bar_colors, alpha=0.85, edgecolor="white")

        # Error bars from bootstrap CI
        yerr_lo = sub["rho"] - sub["ci_lo"]
        yerr_hi = sub["ci_hi"] - sub["rho"]
        ax.errorbar(x, sub["rho"], yerr=[yerr_lo.values, yerr_hi.values],
                    fmt="none", ecolor="black", capsize=3, linewidth=1)

        # Labels
        for i, (_, row) in enumerate(sub.iterrows()):
            va = "bottom" if row["rho"] >= 0 else "top"
            offset = 0.02 if row["rho"] >= 0 else -0.02
            label = f"ρ={row['rho']:+.3f}\np={row['p']:.3f}{row['sig']}"
            ax.text(i, row["rho"] + offset, label, ha="center", va=va, fontsize=7)

        ax.set_xticks(x)
        ax.set_xticklabels([v.replace(" (", "\n(") for v in sub["variant"]],
                           fontsize=7, rotation=0)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Spearman ρ")
        ax.set_title(f"FOMC → {etype}")
        ax.set_ylim(-0.7, 0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"\nSaved plot → {output_path}")


# ─── REPORT ───────────────────────────────────────────────────────────────────

def generate_report(results: pd.DataFrame) -> str:
    """Generate publication-ready robustness table."""
    lines = [
        "=" * 80,
        "CROSS-EVENT SIGNAL ROBUSTNESS: Daily vs Intraday Event Windows",
        "=" * 80,
        "",
    ]

    for etype in ["CPI", "NFP"]:
        lines.append(f"{'─' * 80}")
        lines.append(f"FOMC → {etype}")
        lines.append(f"{'─' * 80}")
        lines.append(f"  {'Variant':<28s} {'Period':<20s} {'ρ':>7s} {'p':>8s} "
                     f"{'n':>4s} {'95% CI':>18s} {'Sig':>4s}")
        lines.append(f"  {'─'*26}  {'─'*18}  {'─'*5}  {'─'*6}  {'─'*3}  {'─'*16}  {'─'*3}")

        sub = results[results["event"] == etype]
        for _, row in sub.iterrows():
            ci = f"[{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}]"
            lines.append(f"  {row['variant']:<28s} {row['period']:<20s} "
                         f"{row['rho']:+.4f}  {row['p']:.4f}  {row['n']:3d}  "
                         f"{ci:>16s}  {row['sig']:>3s}")
        lines.append("")

    # Key findings
    lines += [
        "─" * 80,
        "KEY FINDINGS",
        "─" * 80,
    ]

    # Compare daily vs tight for CPI active period
    cpi_active = results[(results["event"] == "CPI") &
                         (results["period"] == "Active (2021+)")]
    daily_row = cpi_active[cpi_active["variant"] == "Daily (original)"]
    tight_row = cpi_active[cpi_active["variant"] == "Tight 1h (raw)"]

    if len(daily_row) > 0 and len(tight_row) > 0:
        d = daily_row.iloc[0]
        t = tight_row.iloc[0]
        delta_rho = abs(t["rho"]) - abs(d["rho"])
        direction = "STRONGER" if delta_rho > 0 else "WEAKER" if delta_rho < 0 else "UNCHANGED"

        lines += [
            f"",
            f"  CPI Active (2021+):",
            f"    Daily:      ρ = {d['rho']:+.4f}  (p = {d['p']:.4f})",
            f"    Tight 1h:   ρ = {t['rho']:+.4f}  (p = {t['p']:.4f})",
            f"    Change:     Δ|ρ| = {delta_rho:+.4f} → signal is {direction}",
            f"",
        ]

        if delta_rho > 0.03:
            lines.append("    INTERPRETATION: Intraday window produces a STRONGER signal,")
            lines.append("    confirming that daily returns were adding noise. The tight")
            lines.append("    1h window isolates the pure FOMC statement reaction.")
        elif delta_rho < -0.03:
            lines.append("    INTERPRETATION: Intraday window produces a WEAKER signal.")
            lines.append("    This suggests the daily close-to-close captures additional")
            lines.append("    information beyond the 1h statement reaction (e.g., press")
            lines.append("    conference, after-market repricing, late-day flow).")
        else:
            lines.append("    INTERPRETATION: Signal magnitude is similar across windows,")
            lines.append("    suggesting the FOMC reaction is dominated by the immediate")
            lines.append("    statement response regardless of window length.")

    lines += [
        "",
        "─" * 80,
        "RECOMMENDED PAPER LANGUAGE",
        "─" * 80,
        "",
        "  'To verify that cross-event momentum reflects FOMC statement",
        "  reactions rather than confounding intraday factors, we re-estimate",
        "  the signal using 1-hour event windows (13:00-14:00 ET) from",
        "  Alpaca historical bars, following Gürkaynak et al. (2005).",
        "  Table X reports results across daily close-to-close, tight",
        "  (1-hour), and extended (2-hour) windows, with raw, abnormal",
        "  (benchmark-adjusted), and cap-weighted variants. [INSERT",
        "  FINDINGS FROM TABLE ABOVE].'",
        "",
        "=" * 80,
    ]

    return "\n".join(lines)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 70)
    log.info("FOMC INTRADAY INTEGRATION — Signal Re-test")
    log.info("=" * 70)

    # Load
    df, daily, intraday, extended = load_all()

    # Merge intraday returns into pipeline
    df = merge_intraday_returns(df, intraday, daily, extended)

    # Save merged dataset
    df.to_csv(OUTPUT_CSV, index=False)
    log.info(f"\nSaved merged dataset → {OUTPUT_CSV}")

    # Run signal tests
    results = run_signal_tests(df)

    # Plot
    plot_comparison(results, OUTPUT_PLOT)

    # Report
    report = generate_report(results)
    log.info("\n" + report)
    Path(OUTPUT_REPORT).write_text(report, encoding="utf-8")
    log.info(f"Saved report → {OUTPUT_REPORT}")

    # Save results table as CSV too
    results.to_csv("intraday_signal_results.csv", index=False)
    log.info(f"Saved results table → intraday_signal_results.csv")


if __name__ == "__main__":
    main()