"""
pipeline_intraday_rerun.py
===========================
Re-runs all four downstream analyses with intraday FOMC returns
and compares results against the daily baseline.

AUTO-DETECTION:
  If documents_with_intraday.csv exists → uses pre-computed
    prior_fomc_tight column (release+2h intraday window)
  If not → falls back to documents_with_consensus.csv with
    daily close-to-close FOMC returns (original behavior)

ANALYSES RE-RUN:
  1. Decay analysis      — 15-35 day inter-meeting peak
  2. Structural break    — Bai-Perron break at 2021
  3. Unified signal      — decay × consistency composite
  4. Backtest            — Sharpe ratio comparison

For each analysis, runs BOTH daily and intraday side-by-side
so you get a direct comparison in one table.

INPUT FILES (auto-detected):
  documents_with_intraday.csv     ← preferred (has intraday columns)
  documents_with_consensus.csv    ← fallback
  training_dataset.csv            ← for TF-IDF novelty
  fomc_with_novelty.csv           ← optional (FinBERT novelty)
  finbert_embeddings.npz          ← optional (FinBERT embeddings)

OUTPUT:
  pipeline_intraday_rerun_report.txt
  pipeline_intraday_comparison.png

USAGE:
  python pipeline_intraday_rerun.py

Author: Kunj
"""

import warnings, logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats, optimize

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

K_NOV    = 3
N_BOOT   = 2000
RNG      = np.random.default_rng(42)


# ═══════════════════════════════════════════════════════════════════════════════
# AUTO-DETECTING DATA LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_pipeline_data() -> tuple[pd.DataFrame, dict, bool]:
    """
    Auto-detect and load the best available dataset.

    Returns:
      df       — full dataset (all FOMC, CPI, NFP events)
      data     — {"CPI": DataFrame, "NFP": DataFrame} with prior FOMC features
      has_intraday — True if intraday columns are available

    Priority:
      1. documents_with_intraday.csv (has prior_fomc_tight pre-computed)
      2. documents_with_consensus.csv (daily only, compute prior FOMC on the fly)
    """
    # Try intraday first
    intraday_path = Path("documents_with_intraday.csv")
    consensus_path = Path("documents_with_consensus.csv")

    if intraday_path.exists():
        log.info(f"  ✓ Found {intraday_path} — using intraday FOMC returns")
        df = pd.read_csv(intraday_path)
        has_intraday = True
    elif consensus_path.exists():
        log.info(f"  Using {consensus_path} — daily returns only (no intraday file found)")
        df = pd.read_csv(consensus_path)
        has_intraday = False
    else:
        raise FileNotFoundError("Neither documents_with_intraday.csv nor "
                                "documents_with_consensus.csv found!")

    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year

    # Build prior FOMC features for CPI/NFP events
    fomc = df[df["event_type"] == "FOMC"].sort_values("date")
    fomc_dates = fomc["date"].values
    fomc_returns_daily = fomc.set_index("date")["avg_return_pct"].to_dict()

    data = {}
    for etype in ["CPI", "NFP"]:
        evt = df[df["event_type"] == etype].sort_values("date").copy()

        # Always compute daily prior FOMC return (baseline)
        evt["prior_fomc_daily"] = np.nan
        evt["days_since_fomc"] = np.nan

        for idx, row in evt.iterrows():
            prior = fomc_dates[fomc_dates < row["date"]]
            if len(prior) == 0:
                continue
            prior_date = pd.Timestamp(prior[-1])
            evt.at[idx, "days_since_fomc"] = (row["date"] - prior_date).days

            if prior_date in fomc_returns_daily:
                evt.at[idx, "prior_fomc_daily"] = fomc_returns_daily[prior_date]

        # If intraday columns exist, they're already pre-computed
        # (prior_fomc_tight, prior_fomc_abnormal_tight, etc.)
        if has_intraday and "prior_fomc_tight" not in evt.columns:
            log.warning(f"  Intraday file loaded but prior_fomc_tight column missing for {etype}")

        evt = evt.dropna(subset=["prior_fomc_daily", "avg_return_pct", "days_since_fomc"])
        evt["year"] = evt["date"].dt.year
        data[etype] = evt.sort_values("date").reset_index(drop=True)

        n = len(data[etype])
        n_intra = data[etype]["prior_fomc_tight"].notna().sum() if "prior_fomc_tight" in data[etype].columns else 0
        log.info(f"  {etype}: {n} events, {n_intra} with intraday FOMC returns")

    return df, data, has_intraday


def get_fomc_signal_cols(has_intraday: bool) -> list[tuple[str, str]]:
    """
    Return list of (label, column_name) pairs to test.
    Always includes daily. Adds intraday variants if available.
    """
    cols = [("Daily (close-to-close)", "prior_fomc_daily")]
    if has_intraday:
        cols += [
            ("Intraday release+2h (raw)",      "prior_fomc_tight"),
            ("Intraday release+2h (abnormal)",  "prior_fomc_abnormal_tight"),
            ("Intraday release+2h (cap-wt)",    "prior_fomc_capwt_tight"),
        ]
    return cols


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DECAY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

BUCKETS = [
    (1,  14,  "Immediate (1-14d)"),
    (15, 35,  "Inter-meeting (15-35d)"),
    (36, 50,  "Pre-meeting (36-50d)"),
]

def run_decay_analysis(data: dict, has_intraday: bool) -> dict:
    """Re-run decay bucket analysis for each signal variant."""
    log.info("\n" + "=" * 70)
    log.info("1. DECAY ANALYSIS — Inter-Meeting Window")
    log.info("=" * 70)

    results = {}
    signal_cols = get_fomc_signal_cols(has_intraday)

    for etype in ["CPI", "NFP"]:
        evt = data[etype]
        active = evt[evt["year"] >= 2021]

        log.info(f"\n  {etype} (active 2021+, n={len(active)}):")

        for label, col in signal_cols:
            if col not in active.columns or active[col].isna().all():
                continue

            log.info(f"\n    {label}:")
            variant_results = []

            for lo, hi, bucket_label in BUCKETS:
                sub = active[(active["days_since_fomc"] >= lo) &
                             (active["days_since_fomc"] <= hi)]
                valid = sub.dropna(subset=[col, "avg_return_pct"])

                if len(valid) < 5:
                    variant_results.append((bucket_label, np.nan, np.nan, 0))
                    continue

                rho, p = stats.spearmanr(valid[col], valid["avg_return_pct"])
                sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
                log.info(f"      {bucket_label:<25s}: ρ={rho:+.4f}  p={p:.4f}  n={len(valid)}  {sig}")
                variant_results.append((bucket_label, rho, p, len(valid)))

            results[f"{etype}_{label}"] = variant_results

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 2. STRUCTURAL BREAK ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def chow_f(x, y, break_mask):
    """Chow F-statistic for parameter stability."""
    from numpy.linalg import lstsq
    n = len(x)
    X = np.column_stack([np.ones(n), x])

    b_pool, _, _, _ = lstsq(X, y, rcond=None)
    RSS_pool = np.sum((y - X @ b_pool)**2)

    X_pre, y_pre = X[~break_mask], y[~break_mask]
    X_post, y_post = X[break_mask], y[break_mask]

    if len(X_pre) < 4 or len(X_post) < 4:
        return np.nan, np.nan

    b_pre, _, _, _ = lstsq(X_pre, y_pre, rcond=None)
    b_post, _, _, _ = lstsq(X_post, y_post, rcond=None)

    RSS_split = (np.sum((y_pre - X_pre @ b_pre)**2) +
                 np.sum((y_post - X_post @ b_post)**2))

    k = 2
    F = ((RSS_pool - RSS_split) / k) / (RSS_split / (n - 2*k))
    p = 1 - stats.f.cdf(F, k, n - 2*k)
    return F, p


def run_structural_break(data: dict, has_intraday: bool) -> dict:
    """Bai-Perron break-date scan for each signal variant."""
    log.info("\n" + "=" * 70)
    log.info("2. STRUCTURAL BREAK — Bai-Perron Scan")
    log.info("=" * 70)

    results = {}
    signal_cols = get_fomc_signal_cols(has_intraday)

    for etype in ["CPI"]:  # CPI is the main channel
        evt = data[etype]

        for label, col in signal_cols:
            if col not in evt.columns or evt[col].isna().all():
                continue

            valid = evt.dropna(subset=[col, "avg_return_pct"])
            x = valid[col].values
            y = valid["avg_return_pct"].values
            years = valid["year"].values

            best_F, best_p, best_year = 0, 1.0, None
            for break_year in range(2019, 2025):
                mask = years >= break_year
                if mask.sum() < 5 or (~mask).sum() < 5:
                    continue
                F, p = chow_f(x, y, mask)
                if not np.isnan(F) and F > best_F:
                    best_F, best_p, best_year = F, p, break_year

            sig = "✓" if best_p < 0.05 else "~" if best_p < 0.10 else ""
            log.info(f"  {etype} {label}: break={best_year}  F={best_F:.3f}  p={best_p:.4f}  {sig}")

            results[f"{etype}_{label}"] = {
                "break_year": best_year, "F": best_F, "p": best_p
            }

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 3. UNIFIED SIGNAL (DECAY × CONSISTENCY)
# ═══════════════════════════════════════════════════════════════════════════════

def load_novelty(df: pd.DataFrame) -> pd.DataFrame:
    """Load FOMC novelty from fomc_with_novelty.csv or compute via TF-IDF."""
    novelty_path = Path("fomc_with_novelty.csv")
    if novelty_path.exists():
        nov = pd.read_csv(novelty_path)
        nov["date"] = pd.to_datetime(nov["date"])
        log.info(f"  Loaded novelty from {novelty_path}")
        return nov[["date", "novelty", "cosine_sim_consec"]].dropna(subset=["novelty"])

    # TF-IDF fallback
    log.info("  Computing TF-IDF novelty (fomc_with_novelty.csv not found)...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    sent_path = Path("training_dataset.csv")
    if not sent_path.exists():
        log.warning("  training_dataset.csv not found — cannot compute novelty")
        return pd.DataFrame()

    df_sent = pd.read_csv(sent_path)
    fomc_docs = df[df["event_type"] == "FOMC"].sort_values("date").reset_index(drop=True)
    doc_texts = (df_sent.groupby("doc_id")["sentence"]
                 .apply(" ".join).reset_index()
                 .rename(columns={"sentence": "text"}))
    fomc_docs = fomc_docs.merge(doc_texts, on="doc_id", how="inner").reset_index(drop=True)

    tv = TfidfVectorizer(max_features=1000, stop_words="english", ngram_range=(1, 2))
    X = tv.fit_transform(fomc_docs["text"])

    fomc_docs["novelty"] = np.nan
    fomc_docs["cosine_sim_consec"] = np.nan
    for i in range(1, len(fomc_docs)):
        fomc_docs.at[i, "cosine_sim_consec"] = float(cos_sim(X[i], X[i-1])[0, 0])
        if i >= K_NOV:
            sims = [float(cos_sim(X[i], X[j])[0, 0])
                    for j in range(max(0, i - K_NOV), i)]
            fomc_docs.at[i, "novelty"] = 1.0 - max(sims)

    log.info(f"  TF-IDF novelty computed: {fomc_docs['novelty'].notna().sum()} FOMC docs")
    return fomc_docs[["date", "novelty", "cosine_sim_consec"]].dropna(subset=["novelty"])


def run_unified_signal(data: dict, df: pd.DataFrame, has_intraday: bool) -> dict:
    """
    Re-run unified signal (decay × consistency) with each FOMC return variant.

    Signal = FOMC_return × exp(−λ × days) × (1 − novelty)
    """
    log.info("\n" + "=" * 70)
    log.info("3. UNIFIED SIGNAL — Decay × Consistency")
    log.info("=" * 70)

    # Load novelty
    novelty = load_novelty(df)
    if novelty.empty:
        log.warning("  Cannot run unified signal without novelty data")
        return {}

    # Attach novelty to CPI events via prior FOMC date
    fomc = df[df["event_type"] == "FOMC"].sort_values("date")
    fomc = fomc.merge(novelty, on="date", how="left", suffixes=("", "_nov"))
    fomc_novelty_lookup = fomc.set_index("date")["novelty"].dropna().to_dict()

    cpi = data["CPI"].copy()
    fomc_dates = fomc["date"].sort_values().values

    cpi["fomc_novelty"] = np.nan
    for idx, row in cpi.iterrows():
        prior = fomc_dates[fomc_dates < row["date"]]
        if len(prior):
            prior_date = pd.Timestamp(prior[-1])
            if prior_date in fomc_novelty_lookup:
                cpi.at[idx, "fomc_novelty"] = fomc_novelty_lookup[prior_date]

    active = cpi[(cpi["year"] >= 2021)].dropna(subset=["fomc_novelty", "days_since_fomc"])
    log.info(f"  Active CPI with novelty: n={len(active)}")

    if len(active) < 10:
        log.warning("  Too few events for unified signal analysis")
        return {}

    results = {}
    signal_cols = get_fomc_signal_cols(has_intraday)

    for label, col in signal_cols:
        if col not in active.columns or active[col].isna().all():
            continue

        valid = active.dropna(subset=[col])
        if len(valid) < 10:
            continue

        # Fit lambda
        def neg_rho(lam):
            w = (valid[col] * np.exp(-lam * valid["days_since_fomc"])
                 * (1 - valid["fomc_novelty"]))
            r, _ = stats.spearmanr(w, valid["avg_return_pct"])
            return r

        res = optimize.minimize_scalar(neg_rho, bounds=(0.001, 0.3), method="bounded")
        lam = res.x

        # Build signals
        s_plain = valid[col]
        s_decay = valid[col] * np.exp(-lam * valid["days_since_fomc"])
        s_consistency = valid[col] * (1 - valid["fomc_novelty"])
        s_unified = (valid[col] * np.exp(-lam * valid["days_since_fomc"])
                     * (1 - valid["fomc_novelty"]))

        # Evaluate
        variant_results = {}
        for sig_label, sig_vals in [("plain", s_plain), ("decay", s_decay),
                                     ("consistency", s_consistency), ("unified", s_unified)]:
            rho, p = stats.spearmanr(sig_vals, valid["avg_return_pct"])

            # Bootstrap CI
            boot = []
            for _ in range(N_BOOT):
                ix = RNG.integers(0, len(valid), len(valid))
                br, _ = stats.spearmanr(sig_vals.iloc[ix], valid["avg_return_pct"].iloc[ix])
                boot.append(br)
            ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

            sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
            variant_results[sig_label] = {"rho": rho, "p": p, "ci_lo": ci_lo,
                                           "ci_hi": ci_hi, "n": len(valid)}
            log.info(f"  {label} → {sig_label}: ρ={rho:+.4f}  p={p:.4f}  "
                     f"CI=[{ci_lo:+.3f},{ci_hi:+.3f}]  {sig}")

        variant_results["lambda"] = lam
        results[label] = variant_results

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 4. BACKTEST COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest(data: dict, has_intraday: bool) -> dict:
    """Compare signal-based strategy Sharpe ratios across return variants."""
    log.info("\n" + "=" * 70)
    log.info("4. BACKTEST — Sharpe Ratio Comparison")
    log.info("=" * 70)

    results = {}
    signal_cols = get_fomc_signal_cols(has_intraday)

    cpi = data["CPI"]
    active = cpi[cpi["year"] >= 2021].copy()

    for label, col in signal_cols:
        if col not in active.columns or active[col].isna().all():
            continue

        valid = active.dropna(subset=[col, "avg_return_pct"])
        valid = valid.copy()
        valid["signal"] = -np.sign(valid[col])  # hawkish FOMC → short
        valid["trade_return"] = valid["signal"] * valid["avg_return_pct"]

        mean_ret = valid["trade_return"].mean()
        std_ret = valid["trade_return"].std()
        sharpe = mean_ret / std_ret * np.sqrt(12) if std_ret > 0 else 0
        hit_rate = (valid["trade_return"] > 0).mean()
        cum_ret = (1 + valid["trade_return"] / 100).prod() - 1

        log.info(f"  {label}:")
        log.info(f"    Hit rate:  {hit_rate:.1%}")
        log.info(f"    Mean ret:  {mean_ret:+.3f}%")
        log.info(f"    Sharpe:    {sharpe:+.2f}")
        log.info(f"    Cum ret:   {cum_ret:+.1%}")

        results[label] = {
            "hit_rate": hit_rate, "mean_ret": mean_ret,
            "sharpe": sharpe, "cum_ret": cum_ret, "n": len(valid),
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# REPORT & PLOT
# ═══════════════════════════════════════════════════════════════════════════════

def generate_report(decay_results: dict, break_results: dict,
                     unified_results: dict, backtest_results: dict,
                     has_intraday: bool) -> str:
    lines = [
        "=" * 75,
        "PIPELINE INTRADAY RE-RUN — FULL COMPARISON REPORT",
        "=" * 75,
        f"  Data source: {'documents_with_intraday.csv' if has_intraday else 'documents_with_consensus.csv (daily only)'}",
        "",
    ]

    # Decay
    lines += ["─" * 75, "1. DECAY ANALYSIS (Active 2021+)", "─" * 75]
    for key, buckets in decay_results.items():
        lines.append(f"\n  {key}:")
        for bucket_label, rho, p, n in buckets:
            if np.isnan(rho):
                lines.append(f"    {bucket_label:<25s}: insufficient data")
            else:
                sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
                lines.append(f"    {bucket_label:<25s}: ρ={rho:+.4f}  p={p:.4f}  n={n}  {sig}")

    # Structural break
    lines += ["", "─" * 75, "2. STRUCTURAL BREAK (Bai-Perron)", "─" * 75]
    for key, res in break_results.items():
        sig = "✓" if res["p"] < 0.05 else "~" if res["p"] < 0.10 else ""
        lines.append(f"  {key}: break={res['break_year']}  F={res['F']:.3f}  p={res['p']:.4f}  {sig}")

    # Unified signal
    lines += ["", "─" * 75, "3. UNIFIED SIGNAL — Decay × Consistency", "─" * 75]
    for variant_label, sigs in unified_results.items():
        lam = sigs.get("lambda", np.nan)
        lines.append(f"\n  {variant_label} (λ={lam:.4f}, half-life={np.log(2)/max(lam,1e-6):.0f}d):")
        for sig_name in ["plain", "decay", "consistency", "unified"]:
            if sig_name in sigs:
                s = sigs[sig_name]
                sig = "✓" if s["p"] < 0.05 else "~" if s["p"] < 0.10 else ""
                lines.append(f"    {sig_name:<20s}: ρ={s['rho']:+.4f}  p={s['p']:.4f}  "
                             f"CI=[{s['ci_lo']:+.3f},{s['ci_hi']:+.3f}]  n={s['n']}  {sig}")

    # Backtest
    lines += ["", "─" * 75, "4. BACKTEST — Strategy Sharpe Ratios", "─" * 75]
    for label, res in backtest_results.items():
        lines.append(f"  {label}:")
        lines.append(f"    Sharpe={res['sharpe']:+.2f}  Hit={res['hit_rate']:.1%}  "
                     f"Mean={res['mean_ret']:+.3f}%  Cum={res['cum_ret']:+.1%}  n={res['n']}")

    # Summary
    lines += ["", "─" * 75, "SUMMARY: Daily vs Intraday", "─" * 75]
    if has_intraday:
        lines.append("  Intraday FOMC returns (release+2h window) available.")
        lines.append("  Compare 'Daily' rows vs 'Intraday' rows above to assess")
        lines.append("  whether each finding holds with cleaner event-window data.")
    else:
        lines.append("  Only daily FOMC returns available.")
        lines.append("  To add intraday comparison, place documents_with_intraday.csv")
        lines.append("  in this directory and re-run.")

    lines.append("\n" + "=" * 75)
    return "\n".join(lines)


def plot_comparison(decay_results: dict, unified_results: dict,
                     backtest_results: dict, output_path: str):
    """3-panel comparison figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Pipeline Re-Run: Daily vs Intraday FOMC Returns",
                 fontsize=12, fontweight="bold")

    C_DAILY = "#8B8680"
    C_INTRA = "#D4A847"
    C_GREEN = "#0F6E56"

    # Panel 1: Decay buckets (CPI)
    ax = axes[0]
    daily_key = [k for k in decay_results if "CPI" in k and "Daily" in k]
    intra_key = [k for k in decay_results if "CPI" in k and "Intraday" in k and "raw" in k]

    if daily_key:
        buckets_d = decay_results[daily_key[0]]
        labels = [b[0] for b in buckets_d]
        rhos_d = [b[1] for b in buckets_d]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, rhos_d, 0.35, color=C_DAILY, alpha=0.85, label="Daily")

    if intra_key:
        buckets_i = decay_results[intra_key[0]]
        rhos_i = [b[1] for b in buckets_i]
        ax.bar(x + 0.18, rhos_i, 0.35, color=C_INTRA, alpha=0.85, label="Intraday")

    if daily_key:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Spearman ρ")
    ax.set_title("(a) CPI Decay Buckets\n(Active 2021+)")
    ax.legend(fontsize=8)

    # Panel 2: Unified signal
    ax = axes[1]
    sig_names = ["plain", "decay", "consistency", "unified"]
    for i, (variant_label, sigs) in enumerate(unified_results.items()):
        rhos = [sigs.get(s, {}).get("rho", np.nan) for s in sig_names]
        color = C_DAILY if "Daily" in variant_label else C_INTRA
        offset = -0.18 if "Daily" in variant_label else 0.18
        x = np.arange(len(sig_names))
        ax.bar(x + offset, rhos, 0.35, color=color, alpha=0.85,
               label=variant_label.split("(")[0].strip())
        if i >= 1:
            break  # just daily vs intraday raw

    ax.set_xticks(np.arange(len(sig_names)))
    ax.set_xticklabels(sig_names, fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Spearman ρ")
    ax.set_title("(b) Unified Signal Components\n(CPI Active 2021+)")
    ax.legend(fontsize=8)

    # Panel 3: Backtest Sharpe
    ax = axes[2]
    labels_bt = list(backtest_results.keys())
    sharpes = [backtest_results[k]["sharpe"] for k in labels_bt]
    colors = [C_DAILY if "Daily" in k else C_INTRA if "raw" in k else C_GREEN
              for k in labels_bt]
    ax.bar(range(len(labels_bt)), sharpes, color=colors, alpha=0.85)
    ax.set_xticks(range(len(labels_bt)))
    ax.set_xticklabels([k.replace(" (", "\n(").replace("release+2h ", "") for k in labels_bt],
                       fontsize=7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Annualized Sharpe")
    ax.set_title("(c) Strategy Sharpe Ratios\n(CPI Active 2021+)")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"\nSaved plot → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 75)
    log.info("PIPELINE INTRADAY RE-RUN")
    log.info("=" * 75)

    # Load with auto-detection
    df, data, has_intraday = load_pipeline_data()

    # Run all analyses
    decay_results = run_decay_analysis(data, has_intraday)
    break_results = run_structural_break(data, has_intraday)
    unified_results = run_unified_signal(data, df, has_intraday)
    backtest_results = run_backtest(data, has_intraday)

    # Report
    report = generate_report(decay_results, break_results,
                              unified_results, backtest_results, has_intraday)
    log.info("\n" + report)
    Path("pipeline_intraday_rerun_report.txt").write_text(report, encoding="utf-8")
    log.info(f"Saved → pipeline_intraday_rerun_report.txt")

    # Plot
    plot_comparison(decay_results, unified_results, backtest_results,
                    "pipeline_intraday_comparison.png")

    log.info("\n" + "=" * 75)
    log.info("DONE — All analyses complete")
    log.info("=" * 75)


if __name__ == "__main__":
    main()