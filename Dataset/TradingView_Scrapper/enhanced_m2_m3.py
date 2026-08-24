"""
enhanced_m2_m3.py
==================
Enhanced features for Paper 1 analysis modules M2 and M3.

M2 ENHANCEMENTS (Document Complexity):
  Original: word count, sentence count, vocab diversity (structural only)
  New:
    1. Hedging density     — "however", "although", "partly offset" per sentence
    2. Numeric density     — count of numbers per sentence
    3. Directional conflict — ratio of "rose" vs "fell" sentences
    4. Qualifier density   — "seasonally adjusted", "excluding", "less food"
    5. Comparison density  — "compared with", "prior month", "year earlier"

  These capture HOW the BLS describes the data, not just how much they wrote.

M3 ENHANCEMENTS (Volatility Clustering):
  Original: lag-1/2/3 |return|, rolling 3-event mean
  New:
    1. EWMA volatility     — exponentially weighted moving average (GARCH-like)
    2. VIX at event time   — market-implied volatility from VIXCLS.csv
    3. Cross-event spillover — prior FOMC |return| as volatility predictor
    4. Regime streak length — consecutive events in high-vol regime
    5. Surprise magnitude   — |true_surprise| as volatility predictor

INPUT:
  documents_with_consensus.csv
  training_dataset.csv  OR  training_dataset_clean.csv
  VIXCLS.csv
  fomc_dataset.csv  (for cross-event spillover)

OUTPUT:
  enhanced_m2_m3_report.txt
  enhanced_m2_features.png
  enhanced_m3_features.png

USAGE:
  python enhanced_m2_m3.py
"""

import warnings, logging, re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ======================================================================
# M2: ENHANCED DOCUMENT COMPLEXITY FEATURES
# ======================================================================

# Hedging / uncertainty language
HEDGE_PHRASES = [
    r'\bhowever\b', r'\balthough\b', r'\bdespite\b', r'\bnevertheless\b',
    r'\bpartly offset\b', r'\bmore than offset\b', r'\bon the other hand\b',
    r'\bwhile\b.*\bdeclined\b', r'\bwhile\b.*\brose\b',
    r'\bexcluding\b', r'\bapart from\b', r'\bwith the exception\b',
    r'\bremained\b.*\bunchanged\b', r'\bwas little changed\b',
    r'\bmodest\b', r'\bslight\b', r'\bmarginal\b',
]

# Qualifier language (precision/methodology signals)
QUALIFIER_PHRASES = [
    r'\bseasonally adjusted\b', r'\bnot seasonally adjusted\b',
    r'\bannualized\b', r'\bat annual rate\b',
    r'\bpercent change\b', r'\bindex point\b',
    r'\bless food and energy\b', r'\bcore\b',
    r'\bpreliminary\b', r'\brevised\b',
]

# Comparison language (temporal context)
COMPARISON_PHRASES = [
    r'\bcompared with\b', r'\bcompared to\b',
    r'\bprior month\b', r'\bprevious month\b', r'\bpreceding month\b',
    r'\byear earlier\b', r'\byear ago\b', r'\b12 months\b',
    r'\bafter (?:rising|falling|declining|increasing)\b',
    r'\bfollowing a\b',
]

# Direction words
RISE_WORDS = [r'\brose\b', r'\bincreased\b', r'\bgained\b', r'\badvanced\b', r'\baccelerated\b']
FALL_WORDS = [r'\bfell\b', r'\bdeclined\b', r'\bdecreased\b', r'\bdropped\b', r'\bdecelerated\b']


def compute_enhanced_complexity(sent_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute enhanced document complexity features from sentence-level data.

    Returns one row per doc_id with both original and new features.
    """
    log.info("  Computing enhanced M2 features...")

    metrics = []
    for doc_id, grp in sent_df.groupby("doc_id"):
        sentences = grp["sentence"].tolist()
        full_text = " ".join(sentences)
        full_lower = full_text.lower()
        n_sents = len(sentences)

        if n_sents == 0:
            continue

        # --- Original features ---
        words = full_lower.split()
        unique_words = set(words)
        n_words = len(words)

        # --- NEW: Hedging density ---
        hedge_count = sum(
            len(re.findall(p, full_lower)) for p in HEDGE_PHRASES
        )
        hedge_density = hedge_count / n_sents

        # --- NEW: Numeric density ---
        # Count all numbers (integers and decimals) in the text
        numbers = re.findall(r'\b\d+\.?\d*\b', full_text)
        numeric_density = len(numbers) / n_sents

        # --- NEW: Directional conflict ---
        rise_sents = 0
        fall_sents = 0
        for sent in sentences:
            s_lower = sent.lower()
            has_rise = any(re.search(p, s_lower) for p in RISE_WORDS)
            has_fall = any(re.search(p, s_lower) for p in FALL_WORDS)
            if has_rise:
                rise_sents += 1
            if has_fall:
                fall_sents += 1

        total_directional = rise_sents + fall_sents
        if total_directional > 0:
            # Conflict = how balanced rise vs fall mentions are
            # 0 = all same direction, 1 = perfectly split
            minority = min(rise_sents, fall_sents)
            directional_conflict = minority / total_directional
        else:
            directional_conflict = 0.0

        # Also compute raw ratio for interpretability
        rise_ratio = rise_sents / n_sents
        fall_ratio = fall_sents / n_sents

        # --- NEW: Qualifier density ---
        qualifier_count = sum(
            len(re.findall(p, full_lower)) for p in QUALIFIER_PHRASES
        )
        qualifier_density = qualifier_count / n_sents

        # --- NEW: Comparison density ---
        comparison_count = sum(
            len(re.findall(p, full_lower)) for p in COMPARISON_PHRASES
        )
        comparison_density = comparison_count / n_sents

        # --- NEW: Sentence complexity variance ---
        # High variance = mix of simple facts ("CPI rose 0.3%") and
        # complex qualifications ("excluding food and energy, which...")
        sent_lengths = [len(s) for s in sentences]
        sent_len_cv = np.std(sent_lengths) / np.mean(sent_lengths) if np.mean(sent_lengths) > 0 else 0

        metrics.append({
            "doc_id": doc_id,
            # Original
            "n_sentences": n_sents,
            "total_words": n_words,
            "unique_words": len(unique_words),
            "vocab_diversity": len(unique_words) / max(n_words, 1),
            "avg_sent_len": np.mean(sent_lengths),
            # New
            "hedge_density": round(hedge_density, 4),
            "numeric_density": round(numeric_density, 4),
            "directional_conflict": round(directional_conflict, 4),
            "rise_ratio": round(rise_ratio, 4),
            "fall_ratio": round(fall_ratio, 4),
            "qualifier_density": round(qualifier_density, 4),
            "comparison_density": round(comparison_density, 4),
            "sent_len_cv": round(sent_len_cv, 4),
        })

    result = pd.DataFrame(metrics)
    log.info(f"  Computed features for {len(result)} documents")
    return result


def test_m2_features(df: pd.DataFrame, complexity: pd.DataFrame) -> pd.DataFrame:
    """Test all M2 features against |return| and return."""
    log.info("\n" + "=" * 70)
    log.info("M2 ENHANCED: Document Complexity vs Market Reaction")
    log.info("=" * 70)

    merged = df.merge(complexity, on="doc_id", how="left")
    merged["abs_return"] = merged["avg_return_pct"].abs()

    new_features = [
        "hedge_density", "numeric_density", "directional_conflict",
        "rise_ratio", "fall_ratio", "qualifier_density",
        "comparison_density", "sent_len_cv",
    ]
    original_features = [
        "n_sentences", "total_words", "vocab_diversity", "avg_sent_len",
    ]
    all_features = original_features + new_features

    results = []

    for etype in ["CPI", "NFP", "FOMC"]:
        sub = merged[merged["event_type"] == etype]
        log.info(f"\n  {etype} (n={len(sub)}):")
        log.info(f"  {'Feature':<25s} {'vs |return|':>18s} {'vs return':>18s}  sig")
        log.info(f"  {'--'*40}")

        for feat in all_features:
            valid = sub.dropna(subset=[feat, "avg_return_pct"])
            if len(valid) < 15:
                continue

            rho_mag, p_mag = stats.spearmanr(valid[feat], valid["abs_return"])
            rho_ret, p_ret = stats.spearmanr(valid[feat], valid["avg_return_pct"])

            sig = ""
            if p_mag < 0.05 or p_ret < 0.05:
                sig = "**"
            elif p_mag < 0.10 or p_ret < 0.10:
                sig = "*"

            is_new = "NEW" if feat in new_features else ""

            # Only print noteworthy results
            if abs(rho_mag) > 0.08 or abs(rho_ret) > 0.08 or sig:
                log.info(f"  {feat:<25s} rho={rho_mag:+.3f} (p={p_mag:.3f})  "
                         f"rho={rho_ret:+.3f} (p={p_ret:.3f})  {sig} {is_new}")

            results.append({
                "event_type": etype, "feature": feat, "is_new": feat in new_features,
                "rho_magnitude": rho_mag, "p_magnitude": p_mag,
                "rho_return": rho_ret, "p_return": p_ret,
            })

    return pd.DataFrame(results)


# ======================================================================
# M3: ENHANCED VOLATILITY CLUSTERING
# ======================================================================

def compute_enhanced_vol_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute enhanced volatility features for M3.

    New features:
      1. EWMA volatility (exponentially weighted, lambda=0.94)
      2. VIX at event time
      3. Cross-event FOMC spillover
      4. Regime streak length
      5. Surprise magnitude
    """
    log.info("\n  Computing enhanced M3 features...")

    # Load VIX
    vix_path = Path("VIXCLS.csv")
    vix_series = None
    if vix_path.exists():
        vix_raw = pd.read_csv(vix_path)
        vix_raw["observation_date"] = pd.to_datetime(vix_raw["observation_date"])
        vix_raw["VIXCLS"] = pd.to_numeric(vix_raw["VIXCLS"], errors="coerce")
        vix_series = vix_raw.dropna().set_index("observation_date")["VIXCLS"]
        log.info(f"    Loaded VIX: {len(vix_series)} observations")

    # Load FOMC returns for cross-event spillover
    fomc_path = Path("fomc_dataset.csv")
    fomc_returns = {}
    if fomc_path.exists():
        fomc = pd.read_csv(fomc_path)
        fomc["date"] = pd.to_datetime(fomc["date"])
        fomc_returns = dict(zip(fomc["date"], fomc["avg_return_pct"]))
        log.info(f"    Loaded {len(fomc_returns)} FOMC returns")

    enhanced = df.copy()
    enhanced["date"] = pd.to_datetime(enhanced["date"])
    enhanced["abs_return"] = enhanced["avg_return_pct"].abs()

    for etype in ["CPI", "NFP"]:
        mask = enhanced["event_type"] == etype
        sub = enhanced[mask].sort_values("date").copy()
        idx = sub.index

        abs_rets = sub["abs_return"].values
        dates = sub["date"].values
        n = len(sub)

        # --- 1. EWMA volatility (lambda=0.94, standard RiskMetrics) ---
        lam = 0.94
        ewma = np.zeros(n)
        ewma[0] = abs_rets[0] if not np.isnan(abs_rets[0]) else 0
        for i in range(1, n):
            r_prev = abs_rets[i-1] if not np.isnan(abs_rets[i-1]) else ewma[i-1]
            ewma[i] = np.sqrt(lam * ewma[i-1]**2 + (1-lam) * r_prev**2)
        # Shift by 1 to prevent lookahead
        ewma_shifted = np.roll(ewma, 1)
        ewma_shifted[0] = np.nan
        enhanced.loc[idx, "ewma_vol"] = ewma_shifted

        # --- 2. VIX at event time ---
        if vix_series is not None:
            vix_vals = []
            for dt in dates:
                dt = pd.Timestamp(dt)
                window = vix_series.loc[dt - pd.Timedelta(days=5): dt]
                vix_vals.append(float(window.iloc[-1]) if len(window) > 0 else np.nan)
            enhanced.loc[idx, "vix_at_event"] = vix_vals

        # --- 3. Cross-event FOMC spillover ---
        fomc_dates_sorted = sorted(fomc_returns.keys())
        fomc_abs = []
        for dt in dates:
            dt = pd.Timestamp(dt)
            prior = [fd for fd in fomc_dates_sorted if fd < dt]
            if prior:
                last_fomc = prior[-1]
                fomc_abs.append(abs(fomc_returns[last_fomc]))
            else:
                fomc_abs.append(np.nan)
        enhanced.loc[idx, "prior_fomc_abs_ret"] = fomc_abs

        # --- 4. Regime streak length ---
        rolling_vol = pd.Series(abs_rets).shift(1).rolling(3, min_periods=2).mean()
        threshold = rolling_vol.quantile(0.67)
        high_vol = (rolling_vol > threshold).astype(int).values

        streak = np.zeros(n)
        for i in range(1, n):
            if high_vol[i] == high_vol[i-1]:
                streak[i] = streak[i-1] + 1
            else:
                streak[i] = 0
        enhanced.loc[idx, "regime_streak"] = streak

        # --- 5. Surprise magnitude ---
        surprise_col = f"true_surprise_{etype.lower()}"
        if surprise_col in sub.columns:
            enhanced.loc[idx, "abs_surprise"] = sub[surprise_col].abs()

        # --- Original lag features (for comparison) ---
        enhanced.loc[idx, "lag1_abs"] = pd.Series(abs_rets, index=idx).shift(1)
        enhanced.loc[idx, "lag2_abs"] = pd.Series(abs_rets, index=idx).shift(2)
        enhanced.loc[idx, "rolling_vol_3"] = pd.Series(abs_rets, index=idx).shift(1).rolling(3, min_periods=2).mean()

    return enhanced


def test_m3_features(enhanced: pd.DataFrame) -> pd.DataFrame:
    """Test all M3 features against |return|."""
    log.info("\n" + "=" * 70)
    log.info("M3 ENHANCED: Volatility Clustering Features")
    log.info("=" * 70)

    original_feats = ["lag1_abs", "lag2_abs", "rolling_vol_3"]
    new_feats = ["ewma_vol", "vix_at_event", "prior_fomc_abs_ret",
                 "regime_streak", "abs_surprise"]

    all_feats = original_feats + new_feats
    results = []

    for etype in ["CPI", "NFP"]:
        sub = enhanced[enhanced["event_type"] == etype].copy()
        sub["abs_return"] = sub["avg_return_pct"].abs()

        log.info(f"\n  {etype} (n={len(sub)}):")
        log.info(f"  {'Feature':<25s} {'rho':>7s} {'p':>8s} {'n':>5s}  sig")
        log.info(f"  {'--'*30}")

        for feat in all_feats:
            if feat not in sub.columns:
                continue
            valid = sub.dropna(subset=[feat, "abs_return"])
            if len(valid) < 15:
                continue

            rho, p = stats.spearmanr(valid[feat], valid["abs_return"])
            sig = "**" if p < 0.05 else "*" if p < 0.10 else ""
            is_new = "NEW" if feat in new_feats else ""

            log.info(f"  {feat:<25s} {rho:+.4f}  {p:.4f}  {len(valid):4d}  {sig} {is_new}")

            results.append({
                "event_type": etype, "feature": feat, "is_new": feat in new_feats,
                "rho": rho, "p": p, "n": len(valid),
            })

    # Multivariate: combine best features
    log.info("\n  MULTIVARIATE: Ridge regression with combined features")
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    for etype in ["CPI", "NFP"]:
        sub = enhanced[enhanced["event_type"] == etype].copy()
        sub["abs_return"] = sub["avg_return_pct"].abs()

        available = [f for f in all_feats if f in sub.columns]
        valid = sub.dropna(subset=available + ["abs_return"])

        if len(valid) < 30:
            continue

        # Use temporal split (first 70% train, last 30% test)
        split_idx = int(len(valid) * 0.7)
        train = valid.iloc[:split_idx]
        test = valid.iloc[split_idx:]

        for label, feats in [
            ("Original (lag1+lag2+rolling)", ["lag1_abs", "lag2_abs", "rolling_vol_3"]),
            ("+ EWMA", ["lag1_abs", "lag2_abs", "rolling_vol_3", "ewma_vol"]),
            ("+ VIX", ["lag1_abs", "lag2_abs", "rolling_vol_3", "ewma_vol", "vix_at_event"]),
            ("+ FOMC spillover", ["lag1_abs", "lag2_abs", "rolling_vol_3", "ewma_vol",
                                   "vix_at_event", "prior_fomc_abs_ret"]),
            ("Full (all features)", [f for f in available]),
        ]:
            use_feats = [f for f in feats if f in available]
            if len(use_feats) < 2:
                continue

            tr_valid = train.dropna(subset=use_feats)
            te_valid = test.dropna(subset=use_feats)
            if len(tr_valid) < 15 or len(te_valid) < 8:
                continue

            sc = StandardScaler()
            X_tr = sc.fit_transform(tr_valid[use_feats])
            X_te = sc.transform(te_valid[use_feats])
            m = Ridge(alpha=1.0).fit(X_tr, tr_valid["abs_return"])
            pred = m.predict(X_te)
            rho, p = stats.spearmanr(pred, te_valid["abs_return"])
            sig = "**" if p < 0.05 else "*" if p < 0.10 else ""
            log.info(f"  {etype} {label:<30s}: rho={rho:+.4f}  p={p:.4f}  n={len(te_valid)}  {sig}")

    return pd.DataFrame(results)


# ======================================================================
# PLOTTING
# ======================================================================

def plot_m2(df: pd.DataFrame, complexity: pd.DataFrame):
    """Plot enhanced M2 features."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    merged = df.merge(complexity, on="doc_id", how="left")
    merged["abs_return"] = merged["avg_return_pct"].abs()

    new_feats = [
        ("hedge_density", "Hedging Language Density\n(however, although, offset...)"),
        ("numeric_density", "Numeric Density\n(numbers per sentence)"),
        ("directional_conflict", "Directional Conflict\n(rise vs fall balance)"),
        ("comparison_density", "Comparison Density\n(compared with, prior month...)"),
    ]

    colors = {"FOMC": "#534AB7", "CPI": "#D85A30", "NFP": "#0F6E56"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for i, (feat, title) in enumerate(new_feats):
        ax = axes[i // 2, i % 2]
        for etype, color in colors.items():
            sub = merged[(merged["event_type"] == etype)].dropna(subset=[feat, "abs_return"])
            if len(sub) < 5:
                continue
            ax.scatter(sub[feat], sub["abs_return"], c=color, alpha=0.4, s=15, label=etype)
            rho, p = stats.spearmanr(sub[feat], sub["abs_return"])
            if abs(rho) > 0.05:
                m_fit, b_fit = np.polyfit(sub[feat], sub["abs_return"], 1)
                x_line = np.linspace(sub[feat].min(), sub[feat].max(), 50)
                ax.plot(x_line, m_fit * x_line + b_fit, color=color, linewidth=1.5, alpha=0.7)

        ax.set_xlabel(feat)
        ax.set_ylabel("|Return| %")
        ax.set_title(title, fontsize=10)
        if i == 0:
            ax.legend(fontsize=8)

    fig.suptitle("M2 Enhanced: Linguistic Complexity vs Market Reaction",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("enhanced_m2_features.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  Saved -> enhanced_m2_features.png")


def plot_m3(enhanced: pd.DataFrame):
    """Plot enhanced M3 features."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    colors = {"CPI": "#D85A30", "NFP": "#0F6E56"}

    feats = [
        ("lag1_abs", "Lag-1 |Return| (original)"),
        ("ewma_vol", "EWMA Volatility (NEW)"),
        ("vix_at_event", "VIX at Event (NEW)"),
        ("prior_fomc_abs_ret", "Prior FOMC |Return| (NEW)"),
        ("regime_streak", "Regime Streak Length (NEW)"),
        ("abs_surprise", "|Surprise| Magnitude (NEW)"),
    ]

    for i, (feat, title) in enumerate(feats):
        ax = axes[i // 3, i % 3]
        for etype, color in colors.items():
            sub = enhanced[enhanced["event_type"] == etype].dropna(
                subset=[feat, "avg_return_pct"])
            if len(sub) < 5:
                continue
            sub_abs = sub["avg_return_pct"].abs()
            ax.scatter(sub[feat], sub_abs, c=color, alpha=0.4, s=15, label=etype)
            rho, p = stats.spearmanr(sub[feat], sub_abs)
            # Add rho annotation
            ax.text(0.02, 0.98, f"{etype}: rho={rho:+.3f} (p={p:.3f})",
                    transform=ax.transAxes, fontsize=8, va="top", color=color)

        ax.set_xlabel(feat)
        ax.set_ylabel("|Return| %")
        ax.set_title(title, fontsize=10)
        if i == 0:
            ax.legend(fontsize=8)

    fig.suptitle("M3 Enhanced: Volatility Prediction Features",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("enhanced_m3_features.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("  Saved -> enhanced_m3_features.png")


# ======================================================================
# MAIN
# ======================================================================

def main():
    log.info("=" * 70)
    log.info("ENHANCED M2 & M3 ANALYSIS")
    log.info("=" * 70)

    # Load data
    df = pd.read_csv("documents_with_consensus.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Load sentences
    for sent_path in ["training_dataset_clean.csv", "training_dataset.csv"]:
        if Path(sent_path).exists():
            sent = pd.read_csv(sent_path)
            log.info(f"  Loaded {sent_path}: {len(sent)} sentences")
            break
    else:
        log.error("No training dataset found!")
        return

    # M2: Enhanced complexity
    complexity = compute_enhanced_complexity(sent)
    m2_results = test_m2_features(df, complexity)
    plot_m2(df, complexity)

    # M3: Enhanced volatility
    enhanced = compute_enhanced_vol_features(df)
    m3_results = test_m3_features(enhanced)
    plot_m3(enhanced)

    # Save results
    m2_results.to_csv("enhanced_m2_results.csv", index=False)
    m3_results.to_csv("enhanced_m3_results.csv", index=False)

    # Report
    report = []
    report.append("=" * 70)
    report.append("ENHANCED M2 & M3 REPORT")
    report.append("=" * 70)

    report.append("\nM2: NEW features that improve on original complexity metrics")
    sig_m2 = m2_results[(m2_results["is_new"]) &
                         ((m2_results["p_magnitude"] < 0.10) | (m2_results["p_return"] < 0.10))]
    if len(sig_m2) > 0:
        for _, row in sig_m2.iterrows():
            report.append(f"  {row['event_type']} {row['feature']}: "
                         f"vs |ret| rho={row['rho_magnitude']:+.3f} (p={row['p_magnitude']:.3f}), "
                         f"vs ret rho={row['rho_return']:+.3f} (p={row['p_return']:.3f})")
    else:
        report.append("  No new M2 features reached p < 0.10")

    report.append("\nM3: NEW features vs original for volatility prediction")
    sig_m3 = m3_results[m3_results["p"] < 0.10].sort_values(["event_type", "p"])
    for _, row in sig_m3.iterrows():
        new_tag = "NEW" if row["is_new"] else "orig"
        report.append(f"  {row['event_type']} {row['feature']:<25s}: "
                     f"rho={row['rho']:+.4f} (p={row['p']:.4f})  [{new_tag}]")

    report.append("\n" + "=" * 70)

    report_text = "\n".join(report)
    log.info("\n" + report_text)
    Path("enhanced_m2_m3_report.txt").write_text(report_text, encoding="utf-8")
    log.info("  Saved -> enhanced_m2_m3_report.txt")


if __name__ == "__main__":
    main()