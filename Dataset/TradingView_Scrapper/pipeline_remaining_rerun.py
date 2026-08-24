"""
pipeline_remaining_rerun.py
============================
Re-runs the three remaining analyses with intraday FOMC returns:

  1. Placebo / Permutation test  — Is signal specific to correct FOMC pairing?
  2. VIX Controls                — Does VIX explain the signal away?
  3. Sentiment Velocity          — Does reinforcing Fed speech still modulate?

Each analysis runs BOTH daily and intraday variants side-by-side.

AUTO-DETECTION:
  documents_with_intraday.csv  → uses prior_fomc_tight (release+2h)
  documents_with_consensus.csv → fallback (daily only)

INPUT FILES:
  documents_with_intraday.csv  OR  documents_with_consensus.csv
  VIXCLS.csv                   (for VIX controls)
  fed_speeches_2018_2024.csv   (for sentiment velocity)

OUTPUT:
  pipeline_remaining_report.txt
  pipeline_remaining_comparison.png

Author: Kunj
"""

import warnings, logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from numpy.linalg import lstsq

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

N_PERM = 5000
N_BOOT = 2000
RNG    = np.random.default_rng(42)

# Hawk/dove keyword lexicon for sentiment velocity
HAWK_WORDS = {'inflation','restrictive','tightening','raise','hike','higher',
              'hawkish','overshoot','persistent','elevated','upward','price stability',
              'rate increases','above target','too high','insufficiently restrictive'}
DOVE_WORDS = {'growth','accommodation','easing','cut','lower','dovish','slowdown',
              'downside','weakness','support','patience','data-dependent',
              'labor market','softening','below target','sufficiently restrictive'}


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADER (shared)
# ═══════════════════════════════════════════════════════════════════════════════

def load_data():
    """Auto-detect intraday vs daily and build CPI dataset with prior FOMC returns."""
    intraday_path = Path("documents_with_intraday.csv")
    consensus_path = Path("documents_with_consensus.csv")

    if intraday_path.exists():
        log.info(f"  ✓ Found {intraday_path}")
        df = pd.read_csv(intraday_path)
        has_intraday = True
    elif consensus_path.exists():
        log.info(f"  Using {consensus_path} (daily only)")
        df = pd.read_csv(consensus_path)
        has_intraday = False
    else:
        raise FileNotFoundError("No pipeline dataset found!")

    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year

    fomc = df[df["event_type"] == "FOMC"].sort_values("date")
    fomc_dates = fomc["date"].values
    fomc_returns = fomc.set_index("date")["avg_return_pct"].to_dict()

    cpi = df[df["event_type"] == "CPI"].sort_values("date").copy()

    # Build prior FOMC features
    cpi["prior_fomc_daily"] = np.nan
    cpi["days_since_fomc"] = np.nan
    cpi["fomc_date"] = pd.NaT

    # Also build lag-2, lag-3, future for placebo
    for col in ["prior2_fomc_daily", "prior3_fomc_daily", "future_fomc_daily"]:
        cpi[col] = np.nan

    for idx, row in cpi.iterrows():
        prior = fomc[fomc["date"] < row["date"]]
        future = fomc[fomc["date"] > row["date"]]

        if len(prior) >= 1:
            last = prior.iloc[-1]
            cpi.at[idx, "prior_fomc_daily"] = last["avg_return_pct"]
            cpi.at[idx, "days_since_fomc"] = (row["date"] - last["date"]).days
            cpi.at[idx, "fomc_date"] = last["date"]
        if len(prior) >= 2:
            cpi.at[idx, "prior2_fomc_daily"] = prior.iloc[-2]["avg_return_pct"]
        if len(prior) >= 3:
            cpi.at[idx, "prior3_fomc_daily"] = prior.iloc[-3]["avg_return_pct"]
        if len(future) >= 1:
            cpi.at[idx, "future_fomc_daily"] = future.iloc[0]["avg_return_pct"]

    cpi = cpi.dropna(subset=["prior_fomc_daily", "avg_return_pct"])
    cpi["year"] = cpi["date"].dt.year

    n_intra = cpi["prior_fomc_tight"].notna().sum() if "prior_fomc_tight" in cpi.columns else 0
    log.info(f"  CPI events: {len(cpi)}, with intraday: {n_intra}")

    return df, cpi, fomc, has_intraday


def get_signal_cols(has_intraday: bool) -> list[tuple[str, str]]:
    """Return (label, column) pairs to test."""
    cols = [("Daily", "prior_fomc_daily")]
    if has_intraday:
        cols += [
            ("Intraday (raw)", "prior_fomc_tight"),
            ("Intraday (abnormal)", "prior_fomc_abnormal_tight"),
            ("Intraday (cap-wt)", "prior_fomc_capwt_tight"),
        ]
    return cols


# ═══════════════════════════════════════════════════════════════════════════════
# 1. PLACEBO / PERMUTATION TEST
# ═══════════════════════════════════════════════════════════════════════════════

def run_placebo(cpi: pd.DataFrame, has_intraday: bool) -> dict:
    """
    A. Permutation null: shuffle FOMC→CPI pairing 5000 times
    B. Lag-order test: lag-1, lag-2, lag-3, future FOMC
    C. Within-year shuffle
    """
    log.info("\n" + "=" * 70)
    log.info("1. PLACEBO / PERMUTATION TEST")
    log.info("=" * 70)

    results = {}
    signal_cols = get_signal_cols(has_intraday)
    active = cpi[cpi["year"] >= 2021].copy()

    for label, col in signal_cols:
        if col not in active.columns:
            continue
        valid = active.dropna(subset=[col, "avg_return_pct"])
        if len(valid) < 10:
            continue

        x = valid[col].values
        y = valid["avg_return_pct"].values
        true_rho, true_p = stats.spearmanr(x, y)

        # A. Permutation null
        null_rhos = []
        for _ in range(N_PERM):
            perm_x = RNG.permutation(x)
            r, _ = stats.spearmanr(perm_x, y)
            null_rhos.append(r)
        null_rhos = np.array(null_rhos)
        percentile = (np.abs(null_rhos) >= np.abs(true_rho)).mean()
        perm_p = percentile

        log.info(f"\n  {label} ({col}):")
        log.info(f"    True ρ = {true_rho:+.4f}, permutation p = {perm_p:.4f} "
                 f"(percentile = {(1-perm_p)*100:.1f}th)")

        # B. Lag-order test (daily only — need lag-2, lag-3, future columns)
        lag_results = {}
        if "daily" in col:
            for lag_label, lag_col in [("lag-1", col),
                                        ("lag-2", "prior2_fomc_daily"),
                                        ("lag-3", "prior3_fomc_daily"),
                                        ("future", "future_fomc_daily")]:
                if lag_col in valid.columns:
                    lag_valid = active.dropna(subset=[lag_col, "avg_return_pct"])
                    if len(lag_valid) >= 10:
                        lr, lp = stats.spearmanr(lag_valid[lag_col], lag_valid["avg_return_pct"])
                        sig = "✓" if lp < 0.05 else "~" if lp < 0.10 else ""
                        log.info(f"    {lag_label}: ρ = {lr:+.4f}  p = {lp:.4f}  n = {len(lag_valid)}  {sig}")
                        lag_results[lag_label] = (lr, lp, len(lag_valid))

        # C. Within-year shuffle
        within_rhos = []
        for _ in range(N_PERM):
            shuffled = valid.copy()
            for yr in shuffled["year"].unique():
                mask = shuffled["year"] == yr
                shuffled.loc[mask, col] = RNG.permutation(shuffled.loc[mask, col].values)
            r, _ = stats.spearmanr(shuffled[col], shuffled["avg_return_pct"])
            within_rhos.append(r)
        within_rhos = np.array(within_rhos)
        within_p = (np.abs(within_rhos) >= np.abs(true_rho)).mean()
        log.info(f"    Within-year shuffle p = {within_p:.4f} "
                 f"(percentile = {(1-within_p)*100:.1f}th)")

        results[label] = {
            "true_rho": true_rho, "true_p": true_p,
            "perm_p": perm_p, "perm_percentile": (1-perm_p)*100,
            "within_year_p": within_p,
            "lag_results": lag_results, "n": len(valid),
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 2. VIX CONTROLS
# ═══════════════════════════════════════════════════════════════════════════════

def partial_spearman(x, y, *controls):
    """Partial Spearman: residualise ranks on control ranks, then Pearson."""
    n = len(x)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rz_cols = [stats.rankdata(z) for z in controls]
    Z = np.column_stack([np.ones(n)] + rz_cols)
    res_x = rx - Z @ lstsq(Z, rx, rcond=None)[0]
    res_y = ry - Z @ lstsq(Z, ry, rcond=None)[0]
    return stats.pearsonr(res_x, res_y)


def run_vix_controls(cpi: pd.DataFrame, has_intraday: bool) -> dict:
    """Partial correlation controlling for VIX level, FOMC-day VIX, ΔVIX."""
    log.info("\n" + "=" * 70)
    log.info("2. VIX CONTROLS")
    log.info("=" * 70)

    # Load VIX
    vix_path = Path("VIXCLS.csv")
    if not vix_path.exists():
        log.warning("  VIXCLS.csv not found — skipping VIX controls")
        return {}

    vix_raw = pd.read_csv(vix_path)
    vix_raw["observation_date"] = pd.to_datetime(vix_raw["observation_date"])
    vix_raw["VIXCLS"] = pd.to_numeric(vix_raw["VIXCLS"], errors="coerce")
    vix_series = vix_raw.dropna().set_index("observation_date")["VIXCLS"]

    def get_vix(dt):
        dt = pd.Timestamp(dt)
        window = vix_series.loc[dt - pd.Timedelta(days=5): dt]
        return float(window.iloc[-1]) if len(window) else np.nan

    # Attach VIX to CPI events
    active = cpi[cpi["year"] >= 2021].copy()
    active["vix"] = [get_vix(d) for d in active["date"]]
    active["fomc_vix"] = [get_vix(d) if pd.notna(d) else np.nan for d in active["fomc_date"]]
    active = active.dropna(subset=["vix", "fomc_vix"])
    active["vix_change"] = active["vix"] - active["fomc_vix"]

    log.info(f"  Active CPI with VIX: n={len(active)}")

    results = {}
    signal_cols = get_signal_cols(has_intraday)

    control_specs = [
        ("CPI-day VIX",   lambda a: [a["vix"]]),
        ("FOMC-day VIX",  lambda a: [a["fomc_vix"]]),
        ("ΔVIX",          lambda a: [a["vix_change"]]),
        ("VIX + ΔVIX",    lambda a: [a["vix"], a["vix_change"]]),
    ]

    for label, col in signal_cols:
        if col not in active.columns:
            continue
        valid = active.dropna(subset=[col])
        if len(valid) < 10:
            continue

        rho_unc, p_unc = stats.spearmanr(valid[col], valid["avg_return_pct"])
        log.info(f"\n  {label}: unconditional ρ = {rho_unc:+.4f}  p = {p_unc:.4f}")

        variant_results = {"unconditional": (rho_unc, p_unc, 0.0)}

        for ctrl_label, ctrl_fn in control_specs:
            ctrl_vars = ctrl_fn(valid)
            r, p = partial_spearman(valid[col], valid["avg_return_pct"], *ctrl_vars)
            shrink = abs(rho_unc) - abs(r)
            shrink_pct = shrink / abs(rho_unc) * 100 if rho_unc != 0 else 0
            sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
            log.info(f"    Partial | {ctrl_label:<20s}: ρ={r:+.4f}  p={p:.4f}  "
                     f"shrink={shrink_pct:+.1f}%  {sig}")
            variant_results[ctrl_label] = (r, p, shrink_pct)

        # VIX regime interaction
        med_vix = valid["vix"].median()
        for regime_label, mask in [(f"High VIX (≥{med_vix:.0f})", valid["vix"] >= med_vix),
                                    (f"Low VIX (<{med_vix:.0f})", valid["vix"] < med_vix)]:
            sub = valid[mask]
            if len(sub) >= 8:
                rr, rp = stats.spearmanr(sub[col], sub["avg_return_pct"])
                sig = "✓" if rp < 0.05 else "~" if rp < 0.10 else ""
                log.info(f"    {regime_label}: ρ={rr:+.4f}  p={rp:.4f}  n={len(sub)}  {sig}")
                variant_results[regime_label] = (rr, rp, len(sub))

        results[label] = variant_results

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 3. SENTIMENT VELOCITY
# ═══════════════════════════════════════════════════════════════════════════════

def score_speech(text: str) -> float:
    """Score a speech text on hawk/dove scale. Positive = hawkish."""
    text_lower = text.lower()
    hawk = sum(1 for w in HAWK_WORDS if w in text_lower)
    dove = sum(1 for w in DOVE_WORDS if w in text_lower)
    total = hawk + dove
    return (hawk - dove) / total if total > 0 else 0.0


def run_sentiment_velocity(cpi: pd.DataFrame, has_intraday: bool) -> dict:
    """
    Test whether reinforcing Fed speeches between FOMC and CPI
    strengthen the cross-event signal.
    """
    log.info("\n" + "=" * 70)
    log.info("3. SENTIMENT VELOCITY")
    log.info("=" * 70)

    speeches_path = Path("fed_speeches_2018_2024.csv")
    if not speeches_path.exists():
        log.warning("  fed_speeches_2018_2024.csv not found — skipping")
        return {}

    speeches = pd.read_csv(speeches_path)
    speeches["date"] = pd.to_datetime(speeches["date"])
    log.info(f"  Loaded {len(speeches)} Fed speeches")

    active = cpi[cpi["year"] >= 2021].copy()

    results = {}
    signal_cols = get_signal_cols(has_intraday)

    for label, col in signal_cols:
        if col not in active.columns:
            continue
        valid = active.dropna(subset=[col, "avg_return_pct", "fomc_date"])
        if len(valid) < 10:
            continue

        # Score speeches in each inter-meeting window
        valid = valid.copy()
        valid["sv_score"] = np.nan
        valid["n_speeches"] = 0
        valid["is_reinforcing"] = False

        for idx, row in valid.iterrows():
            fomc_dt = pd.Timestamp(row["fomc_date"])
            cpi_dt = row["date"]
            window_speeches = speeches[(speeches["date"] > fomc_dt) &
                                        (speeches["date"] < cpi_dt)]

            if len(window_speeches) == 0:
                continue

            scores = window_speeches["text"].apply(score_speech)
            mean_score = scores.mean()
            valid.at[idx, "sv_score"] = mean_score
            valid.at[idx, "n_speeches"] = len(window_speeches)

            # Reinforcing = speeches align with FOMC direction
            fomc_dir = np.sign(row[col])
            speech_dir = np.sign(mean_score)
            valid.at[idx, "is_reinforcing"] = (fomc_dir == speech_dir) or (mean_score == 0)

        sv_valid = valid.dropna(subset=["sv_score"])
        if len(sv_valid) < 10:
            log.info(f"  {label}: too few events with speech data ({len(sv_valid)})")
            continue

        # Overall signal on SV subset
        rho_plain, p_plain = stats.spearmanr(sv_valid[col], sv_valid["avg_return_pct"])

        # Split by reinforcing/softening
        reinf = sv_valid[sv_valid["is_reinforcing"]]
        soft = sv_valid[~sv_valid["is_reinforcing"]]

        rho_reinf = rho_soft = p_reinf = p_soft = np.nan
        if len(reinf) >= 5:
            rho_reinf, p_reinf = stats.spearmanr(reinf[col], reinf["avg_return_pct"])
        if len(soft) >= 5:
            rho_soft, p_soft = stats.spearmanr(soft[col], soft["avg_return_pct"])

        n_reinf = len(reinf)
        n_soft = len(soft)
        reinf_pct = n_reinf / len(sv_valid) * 100

        sig_plain = "✓" if p_plain < 0.05 else "~" if p_plain < 0.10 else ""
        sig_reinf = "✓" if p_reinf < 0.05 else "~" if p_reinf < 0.10 else ""
        sig_soft = "✓" if p_soft < 0.05 else "~" if p_soft < 0.10 else ""

        log.info(f"\n  {label}:")
        log.info(f"    Plain (SV subset):   ρ={rho_plain:+.4f}  p={p_plain:.4f}  n={len(sv_valid)}  {sig_plain}")
        log.info(f"    Reinforcing:         ρ={rho_reinf:+.4f}  p={p_reinf:.4f}  n={n_reinf}  {sig_reinf}")
        log.info(f"    Softening:           ρ={rho_soft:+.4f}  p={p_soft:.4f}  n={n_soft}  {sig_soft}")
        log.info(f"    Reinforcing windows: {reinf_pct:.0f}%")

        if not np.isnan(rho_reinf):
            delta = abs(rho_reinf) - abs(rho_plain)
            log.info(f"    Δ|ρ| (reinf vs plain): {delta:+.4f} ({delta/abs(rho_plain)*100:+.0f}%)")

        results[label] = {
            "plain": (rho_plain, p_plain, len(sv_valid)),
            "reinforcing": (rho_reinf, p_reinf, n_reinf),
            "softening": (rho_soft, p_soft, n_soft),
            "reinf_pct": reinf_pct,
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def generate_report(placebo: dict, vix: dict, sv: dict, has_intraday: bool) -> str:
    lines = [
        "=" * 75,
        "REMAINING ANALYSES — INTRADAY RE-RUN REPORT",
        "=" * 75,
        f"  Data: {'documents_with_intraday.csv' if has_intraday else 'daily only'}",
        "",
    ]

    # Placebo
    lines += ["─" * 75, "1. PLACEBO / PERMUTATION TEST (CPI Active 2021+)", "─" * 75]
    for label, res in placebo.items():
        lines += [
            f"\n  {label}:",
            f"    True ρ = {res['true_rho']:+.4f}  (p = {res['true_p']:.4f})",
            f"    Permutation p = {res['perm_p']:.4f}  ({res['perm_percentile']:.1f}th percentile)",
            f"    Within-year p = {res['within_year_p']:.4f}",
            f"    n = {res['n']}",
        ]
        if res["lag_results"]:
            lines.append("    Lag-order test:")
            for lag_l, (lr, lp, ln) in res["lag_results"].items():
                sig = "✓" if lp < 0.05 else "~" if lp < 0.10 else ""
                lines.append(f"      {lag_l}: ρ={lr:+.4f}  p={lp:.4f}  n={ln}  {sig}")

    # VIX
    lines += ["", "─" * 75, "2. VIX CONTROLS (CPI Active 2021+)", "─" * 75]
    for label, res in vix.items():
        lines.append(f"\n  {label}:")
        for ctrl_l, vals in res.items():
            if len(vals) == 3:
                r, p, shrink = vals
                sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
                if isinstance(shrink, float) and abs(shrink) < 200:
                    lines.append(f"    {ctrl_l:<25s}: ρ={r:+.4f}  p={p:.4f}  shrink={shrink:+.1f}%  {sig}")
                else:
                    lines.append(f"    {ctrl_l:<25s}: ρ={r:+.4f}  p={p:.4f}  n={int(shrink)}  {sig}")

    # Sentiment velocity
    lines += ["", "─" * 75, "3. SENTIMENT VELOCITY (CPI Active 2021+)", "─" * 75]
    for label, res in sv.items():
        rp, pp, np_ = res["plain"]
        rr, pr, nr = res["reinforcing"]
        rs, ps, ns = res["softening"]
        sig_p = "✓" if pp < 0.05 else "~" if pp < 0.10 else ""
        sig_r = "✓" if pr < 0.05 else "~" if pr < 0.10 else ""
        sig_s = "✓" if ps < 0.05 else "~" if ps < 0.10 else ""
        lines += [
            f"\n  {label}:",
            f"    Plain:        ρ={rp:+.4f}  p={pp:.4f}  n={np_}  {sig_p}",
            f"    Reinforcing:  ρ={rr:+.4f}  p={pr:.4f}  n={nr}  {sig_r}",
            f"    Softening:    ρ={rs:+.4f}  p={ps:.4f}  n={ns}  {sig_s}",
            f"    Reinforcing windows: {res['reinf_pct']:.0f}%",
        ]

    lines.append("\n" + "=" * 75)
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT
# ═══════════════════════════════════════════════════════════════════════════════

def plot_comparison(placebo: dict, vix: dict, sv: dict, output_path: str):
    """3-panel comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Remaining Analyses: Daily vs Intraday",
                 fontsize=12, fontweight="bold")

    C_DAILY = "#8B8680"
    C_INTRA = "#D4A847"

    # Panel 1: Permutation percentile
    ax = axes[0]
    labels = list(placebo.keys())
    percs = [placebo[k]["perm_percentile"] for k in labels]
    colors = [C_DAILY if "Daily" in k else C_INTRA for k in labels]
    ax.barh(range(len(labels)), percs, color=colors, alpha=0.85)
    ax.axvline(95, color="red", linestyle="--", linewidth=1, label="95th pctile")
    ax.axvline(99, color="darkred", linestyle="--", linewidth=1, label="99th pctile")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([l.replace("Intraday ", "Intra\n") for l in labels], fontsize=8)
    ax.set_xlabel("Permutation Percentile")
    ax.set_title("(a) Placebo Test\n(higher = more specific)")
    ax.legend(fontsize=7)
    for i, p in enumerate(percs):
        ax.text(p + 0.5, i, f"{p:.1f}th", va="center", fontsize=8)

    # Panel 2: VIX shrinkage
    ax = axes[1]
    if vix:
        labels_v = list(vix.keys())
        # Get VIX+ΔVIX shrinkage for each variant
        shrinks = []
        for k in labels_v:
            s = vix[k].get("VIX + ΔVIX", (0, 0, 0))
            shrinks.append(s[2] if len(s) == 3 and isinstance(s[2], float) and abs(s[2]) < 200 else 0)
        colors_v = [C_DAILY if "Daily" in k else C_INTRA for k in labels_v]
        ax.bar(range(len(labels_v)), shrinks, color=colors_v, alpha=0.85)
        ax.set_xticks(range(len(labels_v)))
        ax.set_xticklabels([l.replace("Intraday ", "Intra\n") for l in labels_v], fontsize=7)
        ax.set_ylabel("VIX Shrinkage (%)")
        ax.set_title("(b) VIX+ΔVIX Control\nShrinkage (lower = more robust)")
    else:
        ax.text(0.5, 0.5, "VIX data\nnot available", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("(b) VIX Controls")

    # Panel 3: Sentiment velocity — reinforcing vs plain
    ax = axes[2]
    if sv:
        labels_s = list(sv.keys())
        plain_rhos = [sv[k]["plain"][0] for k in labels_s]
        reinf_rhos = [sv[k]["reinforcing"][0] for k in labels_s]
        x = np.arange(len(labels_s))
        ax.bar(x - 0.18, plain_rhos, 0.35, color=C_DAILY, alpha=0.6, label="Plain")
        ax.bar(x + 0.18, reinf_rhos, 0.35, color="#0F6E56", alpha=0.85, label="Reinforcing")
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace("Intraday ", "Intra\n") for l in labels_s], fontsize=7)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Spearman ρ")
        ax.set_title("(c) Sentiment Velocity\n(reinforcing amplifies signal)")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Speech data\nnot available", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("(c) Sentiment Velocity")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"\nSaved → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 75)
    log.info("REMAINING ANALYSES — INTRADAY RE-RUN")
    log.info("=" * 75)

    df, cpi, fomc, has_intraday = load_data()

    placebo_results = run_placebo(cpi, has_intraday)
    vix_results = run_vix_controls(cpi, has_intraday)
    sv_results = run_sentiment_velocity(cpi, has_intraday)

    report = generate_report(placebo_results, vix_results, sv_results, has_intraday)
    log.info("\n" + report)
    Path("pipeline_remaining_report.txt").write_text(report, encoding="utf-8")
    log.info(f"Saved → pipeline_remaining_report.txt")

    plot_comparison(placebo_results, vix_results, sv_results,
                    "pipeline_remaining_comparison.png")

    log.info("\n" + "=" * 75)
    log.info("DONE")
    log.info("=" * 75)


if __name__ == "__main__":
    main()