"""
paper1_robustness.py
=====================
Robustness checks and fixes for Paper 1 before submission.

FIX 1 — M1: Out-of-sample validation of cross-event momentum
  Split: pre-2020 training, post-2020 test
  Checks whether FOMC→CPI/NFP momentum holds in both halves

FIX 2 — M2: Outlier robustness for document complexity
  Remove top 5% by each complexity metric
  Tests whether signal survives outlier removal

FIX 3 — M3: Granger causality test for volatility clustering
  Replaces simple correlation with proper Granger F-test
  Tests: does prior |return| predict current |return| beyond own lag?

FIX 4 — Bootstrap confidence intervals on all rho values
  1000-iteration bootstrap on every key Spearman rho
  Provides 95% CIs for all Paper 1 findings

INPUT FILES:
  documents_with_consensus.csv
  training_dataset.csv

OUTPUTS:
  paper1_fix1_momentum_robustness.png
  paper1_fix2_complexity_outliers.png
  paper1_fix3_granger_causality.png
  paper1_fix4_bootstrap_ci.png
  paper1_robustness_report.txt
"""

import warnings, logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

CONSENSUS_FILE = "documents_with_consensus.csv"
TRAINING_FILE  = "training_dataset.csv"


def load():
    df   = pd.read_csv(CONSENSUS_FILE)
    sent = pd.read_csv(TRAINING_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["abs_return"] = df["avg_return_pct"].abs()
    return df, sent


# ══════════════════════════════════════════════════════════════════════════════
# FIX 1 — M1: OUT-OF-SAMPLE VALIDATION (PRE vs POST 2020)
# ══════════════════════════════════════════════════════════════════════════════

def fix1_momentum_robustness(df: pd.DataFrame) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX 1 — M1 Out-of-Sample Validation")
    log.info("="*60)

    fomc  = df[df["event_type"]=="FOMC"].sort_values("date")
    macro = df[df["event_type"].isin(["CPI","NFP"])].sort_values("date").copy()

    # Build prior FOMC return feature
    macro["prior_fomc_return"] = np.nan
    for idx, row in macro.iterrows():
        prior = fomc[fomc["date"] < row["date"]]
        if len(prior):
            macro.at[idx, "prior_fomc_return"] = prior.iloc[-1]["avg_return_pct"]

    results = {}

    # Test in three windows
    windows = [
        ("Full (2008-2026)",    2008, 2030),
        ("Pre-2020 (2008-2019)", 2008, 2019),
        ("Post-2020 (2020-2026)", 2020, 2030),
    ]

    log.info(f"\n  {'Window':<28} {'Event':<5}  {'rho':>8}  {'p':>8}  {'n':>5}  sig")
    log.info("  " + "-"*65)

    for wlabel, y1, y2 in windows:
        sub = macro[(macro["year"]>=y1) & (macro["year"]<=y2)]
        sub = sub.dropna(subset=["prior_fomc_return","avg_return_pct"])
        for etype in ["CPI","NFP"]:
            esub = sub[sub["event_type"]==etype]
            if len(esub) < 10: continue
            rho, p = stats.spearmanr(esub["prior_fomc_return"], esub["avg_return_pct"])
            sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
            log.info(f"  {wlabel:<28} {etype:<5}  {rho:>+8.4f}  {p:>8.4f}  "
                     f"{len(esub):>5}  {sig}")
            results[f"{wlabel}_{etype}"] = {"rho": rho, "p": p, "n": len(esub)}

    # Momentum decay: pre vs post 2020
    log.info("\n  Momentum decay by lag (pre-2020 vs post-2020):")
    bins = [0, 15, 30, 45, 60]
    for etype in ["CPI"]:
        log.info(f"\n  {etype}:")
        for period_label, y1, y2 in [("pre-2020", 2008, 2019),
                                       ("post-2020", 2020, 2030)]:
            sub = macro[(macro["year"]>=y1) & (macro["year"]<=y2) &
                        (macro["event_type"]==etype)]
            sub = sub.dropna(subset=["prior_fomc_return","avg_return_pct"])
            macro2 = df[df["event_type"]=="FOMC"].sort_values("date")
            sub2   = sub.copy()
            sub2["days_since_fomc"] = np.nan
            for idx, row in sub2.iterrows():
                pr = macro2[macro2["date"] < row["date"]]
                if len(pr):
                    sub2.at[idx,"days_since_fomc"] = (row["date"]-pr.iloc[-1]["date"]).days

            rhos = []
            for i in range(len(bins)-1):
                w = sub2[(sub2["days_since_fomc"]>=bins[i]) &
                          (sub2["days_since_fomc"]<bins[i+1])]
                if len(w) >= 5:
                    r, _ = stats.spearmanr(w["prior_fomc_return"], w["avg_return_pct"])
                    rhos.append((f"{bins[i]}-{bins[i+1]}d", r, len(w)))
            log.info(f"    {period_label}: " +
                     "  ".join([f"{lbl}={r:+.2f}(n={n})" for lbl,r,n in rhos]))

    _plot_fix1(macro, results)
    return results


def _plot_fix1(macro: pd.DataFrame, results: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {"CPI": "#D85A30", "NFP": "#0F6E56"}
    periods = [
        ("Pre-2020",  2008, 2019),
        ("Post-2020", 2020, 2030),
    ]

    # Left: scatter pre-2020
    for col, (period_label, y1, y2) in enumerate(periods):
        ax  = axes[col]
        sub = macro[(macro["year"]>=y1) & (macro["year"]<=y2)]
        sub = sub.dropna(subset=["prior_fomc_return","avg_return_pct"])
        for etype, color in colors.items():
            esub = sub[sub["event_type"]==etype]
            if len(esub) < 5: continue
            ax.scatter(esub["prior_fomc_return"], esub["avg_return_pct"],
                       c=color, alpha=0.55, s=20, label=etype)
            m, b = np.polyfit(esub["prior_fomc_return"], esub["avg_return_pct"], 1)
            x = np.linspace(esub["prior_fomc_return"].min(),
                            esub["prior_fomc_return"].max(), 50)
            ax.plot(x, m*x+b, color=color, linewidth=1.8, alpha=0.8)

        rhos = [f"{e}: ρ={results.get(f'{period_label} ({y1}-{y2})_{e}',{}).get('rho',0):+.3f}"
                for e in ["CPI","NFP"]]
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Prior FOMC return %")
        ax.set_ylabel("Subsequent macro return %")
        ax.set_title(f"{period_label}\n{', '.join(rhos)}", fontweight="500")
        ax.legend(fontsize=9)

    # Right: summary bar chart
    ax = axes[2]
    periods_short = ["Full\n(2008-26)", "Pre-2020\n(2008-19)", "Post-2020\n(2020-26)"]
    windows_labels = ["Full (2008-2026)", "Pre-2020 (2008-2019)", "Post-2020 (2020-2026)"]
    x = np.arange(len(periods_short))
    w = 0.35
    cpi_rhos = [results.get(f"{wl}_CPI", {}).get("rho", 0) for wl in windows_labels]
    nfp_rhos = [results.get(f"{wl}_NFP", {}).get("rho", 0) for wl in windows_labels]
    cpi_ps   = [results.get(f"{wl}_CPI", {}).get("p", 1)   for wl in windows_labels]
    nfp_ps   = [results.get(f"{wl}_NFP", {}).get("p", 1)   for wl in windows_labels]

    bars_c = ax.bar(x - w/2, cpi_rhos, w, label="CPI", color="#D85A30", alpha=0.8)
    bars_n = ax.bar(x + w/2, nfp_rhos, w, label="NFP", color="#0F6E56", alpha=0.8)
    for bars, ps in [(bars_c, cpi_ps), (bars_n, nfp_ps)]:
        for bar, p in zip(bars, ps):
            sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
            if sig:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.005 * np.sign(bar.get_height()),
                        sig, ha="center", fontsize=10, color="#E24B4A")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(periods_short)
    ax.set_ylabel("Spearman rho")
    ax.set_title("Cross-Event Momentum:\nPre vs Post 2020 Validation", fontweight="500")
    ax.legend(fontsize=9)

    plt.suptitle("FIX 1: M1 Out-of-Sample Robustness", fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("paper1_fix1_momentum_robustness.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper1_fix1_momentum_robustness.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIX 2 — M2: OUTLIER ROBUSTNESS FOR DOC COMPLEXITY
# ══════════════════════════════════════════════════════════════════════════════

def fix2_complexity_outliers(df: pd.DataFrame, sent: pd.DataFrame) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX 2 — M2 Outlier Robustness")
    log.info("="*60)

    # Compute complexity features
    metrics = []
    for doc_id, grp in sent.groupby("doc_id"):
        text  = " ".join(grp["sentence"].tolist())
        words = text.lower().split()
        metrics.append({
            "doc_id":         doc_id,
            "total_chars":    len(text),
            "vocab_diversity": len(set(words)) / max(len(words), 1),
            "n_sentences":    len(grp),
        })
    comp = pd.DataFrame(metrics)
    docs = df.merge(comp, on="doc_id", how="left")

    results = {}
    feat_pairs = [
        ("CPI", "total_chars"),
        ("FOMC", "vocab_diversity"),
        ("FOMC", "n_sentences"),
    ]

    log.info(f"\n  {'Event':<6}  {'Feature':<18}  {'All':>8}  "
             f"{'No top5%':>10}  {'No top10%':>11}  {'No outliers±3σ':>14}")
    log.info("  " + "-"*75)

    for etype, feat in feat_pairs:
        sub = docs[docs["event_type"]==etype].dropna(subset=[feat,"abs_return"])
        rhos = {}

        # Full sample
        r0, p0 = stats.spearmanr(sub[feat], sub["abs_return"])
        rhos["all"] = (r0, p0, len(sub))

        # Remove top 5%
        thresh5 = sub[feat].quantile(0.95)
        s5 = sub[sub[feat] <= thresh5]
        r5, p5 = stats.spearmanr(s5[feat], s5["abs_return"])
        rhos["no_top5"] = (r5, p5, len(s5))

        # Remove top 10%
        thresh10 = sub[feat].quantile(0.90)
        s10 = sub[sub[feat] <= thresh10]
        r10, p10 = stats.spearmanr(s10[feat], s10["abs_return"])
        rhos["no_top10"] = (r10, p10, len(s10))

        # Remove ±3σ outliers
        mu, sg = sub[feat].mean(), sub[feat].std()
        s3 = sub[(sub[feat] >= mu-3*sg) & (sub[feat] <= mu+3*sg)]
        r3, p3 = stats.spearmanr(s3[feat], s3["abs_return"])
        rhos["no_3sig"] = (r3, p3, len(s3))

        sig_all = "✓" if p0 < 0.05 else "~" if p0 < 0.10 else ""
        robust  = "ROBUST" if all(abs(rhos[k][0]) > 0.08 for k in rhos) else "FRAGILE"
        log.info(f"  {etype:<6}  {feat:<18}  "
                 f"{r0:>+6.3f}{sig_all}  "
                 f"{r5:>+8.3f}{'✓' if p5<0.05 else '~' if p5<0.10 else ' '}  "
                 f"{r10:>+9.3f}{'✓' if p10<0.05 else '~' if p10<0.10 else ' '}  "
                 f"{r3:>+12.3f}  → {robust}")
        results[f"{etype}_{feat}"] = rhos

    _plot_fix2(docs, results)
    return results


def _plot_fix2(docs: pd.DataFrame, results: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    feat_configs = [
        ("CPI",  "total_chars",     "CPI: Document length (chars)"),
        ("FOMC", "vocab_diversity",  "FOMC: Vocabulary diversity"),
        ("FOMC", "n_sentences",      "FOMC: Number of sentences"),
    ]
    colors = {"CPI": "#D85A30", "FOMC": "#534AB7"}
    cut_names = ["all", "no_top5", "no_top10", "no_3sig"]
    cut_labels = ["Full", "No top 5%", "No top 10%", "No ±3σ"]

    for col, (etype, feat, title) in enumerate(feat_configs):
        sub = docs[docs["event_type"]==etype].dropna(subset=[feat,"abs_return"])
        color = colors[etype]

        # Top row: scatter with regression line
        ax = axes[0, col]
        ax.scatter(sub[feat], sub["abs_return"], c=color, alpha=0.4, s=15)
        m, b = np.polyfit(sub[feat], sub["abs_return"], 1)
        x = np.linspace(sub[feat].min(), sub[feat].max(), 50)
        ax.plot(x, m*x+b, color="navy", linewidth=1.8)
        rho, p = stats.spearmanr(sub[feat], sub["abs_return"])
        ax.set_title(f"{title}\nFull: ρ={rho:+.3f} p={p:.3f}", fontweight="500", fontsize=9)
        ax.set_ylabel("|Return| %")
        ax.set_xlabel(feat)

        # Bottom row: rho robustness bar chart
        ax = axes[1, col]
        key = f"{etype}_{feat}"
        if key in results:
            rho_vals = [results[key][k][0] for k in cut_names]
            p_vals   = [results[key][k][1] for k in cut_names]
            bar_cols = [color if p < 0.10 else "#B4B2A9" for p in p_vals]
            bars = ax.bar(range(len(cut_names)), rho_vals,
                          color=bar_cols, alpha=0.8, edgecolor="white")
            ax.axhline(0, color="black", linewidth=0.5)
            for bar, p in zip(bars, p_vals):
                sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
                if sig:
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.002,
                            sig, ha="center", fontsize=10)
            ax.set_xticks(range(len(cut_names)))
            ax.set_xticklabels(cut_labels, fontsize=8)
            ax.set_ylabel("Spearman rho")
            ax.set_title(f"Robustness to outlier removal", fontsize=9, fontweight="500")

    plt.suptitle("FIX 2: M2 Outlier Robustness Check",
                 fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("paper1_fix2_complexity_outliers.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper1_fix2_complexity_outliers.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIX 3 — M3: GRANGER CAUSALITY TEST
# ══════════════════════════════════════════════════════════════════════════════

def fix3_granger_causality(df: pd.DataFrame) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX 3 — M3 Granger Causality Test")
    log.info("="*60)

    results = {}

    for etype in ["CPI", "NFP"]:
        sub = df[df["event_type"]==etype].sort_values("date").reset_index(drop=True)
        sub["abs_ret"] = sub["abs_return"]

        # Build lag matrix
        for lag in [1, 2, 3]:
            sub[f"lag{lag}"] = sub["abs_ret"].shift(lag)

        sub = sub.dropna(subset=["lag1","lag2","lag3","abs_ret"])
        n   = len(sub)
        log.info(f"\n  {etype}: n={n}")

        # Granger causality: does lag1 predict beyond AR(2) baseline?
        # Restricted: Y ~ lag2 + lag3
        # Unrestricted: Y ~ lag1 + lag2 + lag3
        # F-test comparing residuals

        from numpy.linalg import lstsq

        y = sub["abs_ret"].values

        # Restricted model (lag2, lag3 only)
        X_r = np.column_stack([np.ones(n), sub["lag2"].values, sub["lag3"].values])
        beta_r, _, _, _ = lstsq(X_r, y, rcond=None)
        resid_r = y - X_r @ beta_r
        RSS_r   = np.sum(resid_r**2)

        # Unrestricted model (lag1, lag2, lag3)
        X_u = np.column_stack([np.ones(n), sub["lag1"].values,
                                sub["lag2"].values, sub["lag3"].values])
        beta_u, _, _, _ = lstsq(X_u, y, rcond=None)
        resid_u = y - X_u @ beta_u
        RSS_u   = np.sum(resid_u**2)

        # F statistic: (RSS_r - RSS_u) / q / (RSS_u / (n-k))
        q = 1   # one additional lag
        k = 4   # params in unrestricted
        F = ((RSS_r - RSS_u) / q) / (RSS_u / (n - k))
        p_val = 1 - stats.f.cdf(F, q, n - k)

        log.info(f"  Granger F({q},{n-k}) = {F:.3f}  p = {p_val:.4f}  "
                 f"{'✓ GRANGER CAUSAL' if p_val<0.05 else '~ marginal' if p_val<0.10 else '✗ not causal'}")

        # Also: autocorrelation function (Ljung-Box)
        from scipy.stats import chi2
        rhos_ac = [sub["abs_ret"].autocorr(lag=l) for l in range(1, 7)]
        n_ac = len(sub)
        Q = n_ac * (n_ac + 2) * sum((r**2)/(n_ac - h)
                                     for h, r in enumerate(rhos_ac, 1))
        p_lb = 1 - chi2.cdf(Q, df=len(rhos_ac))
        log.info(f"  Ljung-Box Q(6) = {Q:.3f}  p = {p_lb:.4f}  "
                 f"{'✓ serial correlation present' if p_lb<0.05 else '✗'}")

        results[etype] = {
            "F": F, "p_granger": p_val,
            "Q_lb": Q, "p_lb": p_lb,
            "rhos_ac": rhos_ac,
            "RSS_restricted": RSS_r,
            "RSS_unrestricted": RSS_u,
        }

    _plot_fix3(df, results)
    return results


def _plot_fix3(df: pd.DataFrame, results: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    colors = {"CPI": "#D85A30", "NFP": "#0F6E56"}

    for row_i, etype in enumerate(["CPI", "NFP"]):
        sub = df[df["event_type"]==etype].sort_values("date")
        sub["abs_ret"] = sub["abs_return"]

        # Left: autocorrelation function
        ax = axes[row_i, 0]
        lags = list(range(1, 7))
        rhos = results[etype]["rhos_ac"]
        bars = ax.bar(lags, rhos, color=colors[etype], alpha=0.8, edgecolor="white")

        # Confidence interval: ±2/√n
        n  = len(sub.dropna())
        ci = 2 / np.sqrt(n)
        ax.axhline(ci,  color="navy", linewidth=1.2, linestyle="--", alpha=0.6,
                   label=f"±2/√n={ci:.3f}")
        ax.axhline(-ci, color="navy", linewidth=1.2, linestyle="--", alpha=0.6)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xticks(lags)
        ax.set_xlabel("Lag")
        ax.set_ylabel("Autocorrelation")
        ax.set_title(f"{etype}: |Return| Autocorrelation Function\n"
                     f"Ljung-Box Q(6): p={results[etype]['p_lb']:.4f}  "
                     f"{'✓' if results[etype]['p_lb']<0.05 else ''}",
                     fontweight="500")
        ax.legend(fontsize=8)

        # Right: Granger test visualization
        ax = axes[row_i, 1]
        # Show: RSS restricted vs unrestricted
        rss_vals = [results[etype]["RSS_restricted"],
                    results[etype]["RSS_unrestricted"]]
        bars = ax.bar(["Without lag-1\n(restricted)",
                        "With lag-1\n(unrestricted)"],
                      rss_vals, color=["#B4B2A9", colors[etype]], alpha=0.8,
                      edgecolor="white")
        for bar, val in zip(bars, rss_vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() * 0.98, f"{val:.1f}",
                    ha="center", va="top", fontsize=10, color="white",
                    fontweight="500")
        ax.set_ylabel("Residual Sum of Squares")
        ax.set_title(f"{etype}: Granger Causality Test\n"
                     f"F={results[etype]['F']:.3f}  p={results[etype]['p_granger']:.4f}  "
                     f"{'✓ lag-1 Granger-causes |return|' if results[etype]['p_granger']<0.05 else '~ marginal'}",
                     fontweight="500")

    plt.suptitle("FIX 3: M3 Granger Causality — Does Prior Volatility Cause Current Volatility?",
                 fontweight="500", fontsize=11)
    plt.tight_layout()
    plt.savefig("paper1_fix3_granger_causality.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper1_fix3_granger_causality.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIX 4 — BOOTSTRAP CONFIDENCE INTERVALS
# ══════════════════════════════════════════════════════════════════════════════

def fix4_bootstrap_ci(df: pd.DataFrame) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX 4 — Bootstrap Confidence Intervals (95%)")
    log.info("="*60)

    rng     = np.random.default_rng(42)
    N_BOOT  = 2000
    results = {}

    # All key findings to bootstrap
    fomc_all = df[df["event_type"]=="FOMC"].sort_values("date")
    macro    = df[df["event_type"].isin(["CPI","NFP"])].sort_values("date").copy()
    macro["prior_fomc_return"] = np.nan
    for idx, row in macro.iterrows():
        prior = fomc_all[fomc_all["date"] < row["date"]]
        if len(prior):
            macro.at[idx,"prior_fomc_return"] = prior.iloc[-1]["avg_return_pct"]

    findings = [
        ("M1: FOMC→CPI momentum",
         macro[macro["event_type"]=="CPI"].dropna(subset=["prior_fomc_return","avg_return_pct"]),
         "prior_fomc_return", "avg_return_pct"),
        ("M1: FOMC→NFP momentum",
         macro[macro["event_type"]=="NFP"].dropna(subset=["prior_fomc_return","avg_return_pct"]),
         "prior_fomc_return", "avg_return_pct"),
        ("M3: CPI vol clustering",
         df[df["event_type"]=="CPI"].sort_values("date").assign(
             lag1_abs=lambda x: x["abs_return"].shift(1)
         ).dropna(subset=["lag1_abs","abs_return"]),
         "lag1_abs", "abs_return"),
        ("M3: NFP vol clustering",
         df[df["event_type"]=="NFP"].sort_values("date").assign(
             lag1_abs=lambda x: x["abs_return"].shift(1)
         ).dropna(subset=["lag1_abs","abs_return"]),
         "lag1_abs", "abs_return"),
    ]

    log.info(f"\n  {'Finding':<30}  {'rho':>8}  {'95% CI':>18}  {'p':>8}  sig")
    log.info("  " + "-"*75)

    for name, sub, x_col, y_col in findings:
        x = sub[x_col].values
        y = sub[y_col].values
        n = len(x)

        # Point estimate
        rho_obs, p_obs = stats.spearmanr(x, y)

        # Bootstrap
        boot_rhos = []
        for _ in range(N_BOOT):
            idx  = rng.integers(0, n, n)
            r, _ = stats.spearmanr(x[idx], y[idx])
            boot_rhos.append(r)

        ci_lo = np.percentile(boot_rhos, 2.5)
        ci_hi = np.percentile(boot_rhos, 97.5)
        sig   = "✓" if p_obs < 0.05 else "~" if p_obs < 0.10 else ""

        log.info(f"  {name:<30}  {rho_obs:>+8.4f}  "
                 f"[{ci_lo:>+7.4f}, {ci_hi:>+7.4f}]  {p_obs:>8.4f}  {sig}")

        results[name] = {
            "rho": rho_obs, "p": p_obs,
            "ci_lo": ci_lo, "ci_hi": ci_hi,
            "boot_dist": boot_rhos,
        }

    _plot_fix4(results)
    return results


def _plot_fix4(results: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 5))
    if n == 1:
        axes = [axes]

    colors_map = {
        "M1: FOMC→CPI momentum": "#D85A30",
        "M1: FOMC→NFP momentum": "#0F6E56",
        "M3: CPI vol clustering": "#D85A30",
        "M3: NFP vol clustering": "#0F6E56",
    }

    for ax, (name, res) in zip(axes, results.items()):
        dist  = res["boot_dist"]
        color = colors_map.get(name, "#534AB7")

        ax.hist(dist, bins=50, color=color, alpha=0.7, edgecolor="none",
                density=True)
        ax.axvline(res["rho"],   color="black",  linewidth=2,
                   label=f"ρ={res['rho']:+.3f}")
        ax.axvline(res["ci_lo"], color="navy", linewidth=1.5, linestyle="--",
                   label=f"95% CI [{res['ci_lo']:+.3f}, {res['ci_hi']:+.3f}]")
        ax.axvline(res["ci_hi"], color="navy", linewidth=1.5, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")

        # Shade the CI
        xs = np.array(dist)
        ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 10],
                          res["ci_lo"], res["ci_hi"],
                          alpha=0.12, color=color)

        sig = "✓ p<0.05" if res["p"] < 0.05 else "~ p<0.10" if res["p"] < 0.10 else ""
        ax.set_title(f"{name}\n{sig}", fontweight="500", fontsize=9)
        ax.set_xlabel("Bootstrap ρ")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

    plt.suptitle("FIX 4: Bootstrap 95% Confidence Intervals (n=2000 iterations)",
                 fontweight="500", fontsize=11)
    plt.tight_layout()
    plt.savefig("paper1_fix4_bootstrap_ci.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper1_fix4_bootstrap_ci.png")


# ══════════════════════════════════════════════════════════════════════════════
# REPORT + MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("="*60)
    log.info("Paper 1 Robustness Checks")
    log.info("="*60)

    df, sent = load()

    r1 = fix1_momentum_robustness(df)
    r2 = fix2_complexity_outliers(df, sent)
    r3 = fix3_granger_causality(df)
    r4 = fix4_bootstrap_ci(df)

    # Summary report
    lines = [
        "="*65,
        "PAPER 1 ROBUSTNESS REPORT",
        "="*65, "",
        "─"*65,
        "FIX 1: M1 Cross-Event Momentum — Pre/Post 2020 Validation",
        "─"*65,
    ]
    for key, res in r1.items():
        sig = "✓" if res["p"] < 0.05 else "~" if res["p"] < 0.10 else ""
        lines.append(f"  {key:<35}: rho={res['rho']:+.4f}  p={res['p']:.4f}  {sig}")

    lines += ["", "─"*65, "FIX 2: M2 Outlier Robustness", "─"*65]
    for key, rhos in r2.items():
        verdict = ("ROBUST" if all(abs(rhos[k][0])>0.08 for k in rhos)
                   else "FRAGILE")
        lines.append(f"  {key}: full={rhos['all'][0]:+.3f}  "
                     f"no_top5={rhos['no_top5'][0]:+.3f}  "
                     f"no_top10={rhos['no_top10'][0]:+.3f}  → {verdict}")

    lines += ["", "─"*65, "FIX 3: M3 Granger Causality", "─"*65]
    for etype, res in r3.items():
        gc = "✓ GRANGER CAUSAL" if res["p_granger"]<0.05 else "✗ not significant"
        lines.append(f"  {etype}: F={res['F']:.3f}  p={res['p_granger']:.4f}  {gc}")
        lines.append(f"  {etype}: Ljung-Box Q(6) p={res['p_lb']:.4f}")

    lines += ["", "─"*65, "FIX 4: Bootstrap 95% CIs", "─"*65]
    for name, res in r4.items():
        lines.append(f"  {name}: rho={res['rho']:+.4f}  "
                     f"95%CI=[{res['ci_lo']:+.4f}, {res['ci_hi']:+.4f}]")

    lines += ["", "="*65]
    report = "\n".join(lines)
    log.info("\n" + report)
    Path("paper1_robustness_report.txt").write_text(report, encoding="utf-8")
    log.info("\nOutputs: paper1_fix1_*.png through paper1_fix4_*.png")


if __name__ == "__main__":
    main()