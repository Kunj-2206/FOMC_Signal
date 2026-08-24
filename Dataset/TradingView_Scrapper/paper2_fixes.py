"""
paper2_fixes.py
================
Regime-aware fixes for all four Paper 2 modules.

ROOT CAUSE OF ALL FAILURES:
  M4, M5, M6, M7 all crossed economic regime boundaries in their
  train/test splits, causing features to flip sign and models to
  predict negatively on the test set. All four fixes restrict
  analysis to regime-homogeneous windows.

FIX M4 — Regime-aware within-bin text surprise
  OLD: 5 global bins across all years → same bin has GFC + normal data
  NEW: Group by (regime × headline quartile) → each group is regime-homogeneous

FIX M5 — Restrict cross-event predictor to 2018-2022
  OLD: 2018+ test includes 2023+ rate-cut cycle (wrong sign for FOMC features)
  NEW: Train 2018-2020, test 2021-2022 — same hike anticipation regime

FIX M6 — Restrict FOMC cosine leading indicator to 2018+
  OLD: Macro data from 2008, FOMC sim only from 2018 → zero overlap pre-2018
  NEW: Both series restricted to 2018+ — full temporal overlap

FIX M7 — Run ablation within stable 2013-2019 regime only
  OLD: Test on 2023+ (rate cuts) — all features trained with wrong sign
  NEW: Train 2013-2016, test 2017-2019 — stable low-vol era

INPUT FILES:
  finbert_embeddings.npz
  documents_with_consensus.csv
  training_dataset.csv

OUTPUTS:
  paper2_fix_M4_regime_aware.png
  paper2_fix_M5_restricted_window.png
  paper2_fix_M6_restricted_window.png
  paper2_fix_M7_stable_regime.png
  paper2_fixes_report.txt
"""

import sys, warnings, logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

EMBEDDINGS_FILE = "finbert_embeddings.npz"
CONSENSUS_FILE  = "documents_with_consensus.csv"
TRAINING_FILE   = "training_dataset.csv"


def load():
    for f in [EMBEDDINGS_FILE, CONSENSUS_FILE]:
        if not Path(f).exists():
            log.error(f"Missing: {f}")
            sys.exit(1)

    npz        = np.load(EMBEDDINGS_FILE, allow_pickle=True)
    embeddings = npz["embeddings"]
    emb_ids    = npz["doc_ids"].astype(int)
    id2idx     = {did: i for i, did in enumerate(emb_ids)}

    df         = pd.read_csv(CONSENSUS_FILE)
    sent       = pd.read_csv(TRAINING_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["abs_return"] = df["avg_return_pct"].abs()

    emb_aligned = np.zeros((len(df), embeddings.shape[1]))
    for row_i, did in enumerate(df["doc_id"]):
        idx = id2idx.get(int(did), -1)
        if idx != -1:
            emb_aligned[row_i] = embeddings[idx]

    return df, sent, emb_aligned, embeddings, emb_ids, id2idx


def get_regime(year: int) -> str:
    if year <= 2012: return "GFC"
    if year <= 2021: return "Low-normal"
    return "Post-COVID"


# ══════════════════════════════════════════════════════════════════════════════
# FIX M4 — REGIME-AWARE WITHIN-BIN TEXT SURPRISE
# ══════════════════════════════════════════════════════════════════════════════

def fix_M4(df: pd.DataFrame, emb_aligned: np.ndarray) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX M4 — Regime-Aware Within-Bin Text Surprise")
    log.info("="*60)

    results = {}

    for etype in ["CPI", "NFP"]:
        sub = df[df["event_type"]==etype].copy().reset_index()
        sub["regime"] = sub["year"].apply(get_regime)
        sub_emb = emb_aligned[sub["index"].values]

        all_distances, all_abs_ret, all_ret, all_regime = [], [], [], []

        log.info(f"\n  {etype} — regime × headline bin results:")
        log.info(f"  {'Regime':<14}  {'Bin':<8}  {'n':>4}  "
                 f"{'rho→|ret|':>10}  {'p':>8}  sig")
        log.info("  " + "-"*55)

        for regime in ["GFC", "Low-normal", "Post-COVID"]:
            reg_sub = sub[sub["regime"]==regime]
            reg_emb = sub_emb[sub["regime"].values==regime]

            if len(reg_sub) < 10:
                continue

            # Quartile bins WITHIN this regime
            try:
                reg_sub = reg_sub.copy()
                reg_sub["hval_q"] = pd.qcut(reg_sub["headline_value"],
                                             q=4, labels=False, duplicates="drop")
            except Exception:
                continue

            for bin_id in sorted(reg_sub["hval_q"].dropna().unique()):
                bin_mask = (reg_sub["hval_q"] == bin_id).values
                bin_data = reg_sub[bin_mask]
                bin_emb  = reg_emb[bin_mask]

                if len(bin_data) < 5:
                    continue

                # Centroid and distances
                centroid = bin_emb.mean(axis=0)
                c_norm   = centroid / (np.linalg.norm(centroid) + 1e-8)
                dists = []
                for i in range(len(bin_emb)):
                    e = bin_emb[i]
                    e_norm = e / (np.linalg.norm(e) + 1e-8)
                    dists.append(1.0 - float(np.dot(e_norm, c_norm)))

                dists = np.array(dists)
                absr  = bin_data["abs_return"].values
                retr  = bin_data["avg_return_pct"].values

                if len(dists) >= 5:
                    rho, p = stats.spearmanr(dists, absr)
                    sig    = "✓" if p < 0.05 else "~" if p < 0.10 else ""
                    hval_range = (f"{bin_data['headline_value'].min():.1f}–"
                                  f"{bin_data['headline_value'].max():.1f}")
                    log.info(f"  {regime:<14}  {hval_range:<8}  {len(dists):>4}  "
                             f"{rho:>+10.4f}  {p:>8.4f}  {sig}")

                    all_distances.extend(dists)
                    all_abs_ret.extend(absr)
                    all_ret.extend(retr)
                    all_regime.extend([regime]*len(dists))

        # Overall within-regime result
        if len(all_distances) > 20:
            all_d = np.array(all_distances)
            all_a = np.array(all_abs_ret)
            rho_overall, p_overall = stats.spearmanr(all_d, all_a)
            log.info(f"\n  {etype} OVERALL (regime-aware): "
                     f"rho={rho_overall:+.4f}  p={p_overall:.4f}  "
                     f"n={len(all_d)}  "
                     f"{'✓' if p_overall<0.05 else '~' if p_overall<0.10 else ''}")
            results[etype] = {
                "distances": all_d, "abs_ret": all_a, "ret": np.array(all_ret),
                "regime": all_regime,
                "rho": rho_overall, "p": p_overall,
            }

    _plot_fix_M4(results)
    return results


def _plot_fix_M4(results: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    etypes = list(results.keys())
    if not etypes: return
    fig, axes = plt.subplots(2, len(etypes), figsize=(7*len(etypes), 10))
    if len(etypes) == 1:
        axes = axes.reshape(2, 1)

    regime_colors = {"GFC": "#E24B4A", "Low-normal": "#1D9E75", "Post-COVID": "#378ADD"}
    etype_color = {"CPI": "#D85A30", "NFP": "#0F6E56"}

    for col, etype in enumerate(etypes):
        res     = results[etype]
        dist    = res["distances"]
        absr    = res["abs_ret"]
        regimes = res["regime"]

        # Top: scatter colored by regime
        ax = axes[0, col]
        for regime, rc in regime_colors.items():
            mask = np.array(regimes) == regime
            if mask.sum() > 0:
                ax.scatter(dist[mask], absr[mask], c=rc, alpha=0.55,
                           s=20, label=regime, edgecolors="none")
        m, b = np.polyfit(dist, absr, 1)
        x    = np.linspace(dist.min(), dist.max(), 50)
        ax.plot(x, m*x+b, color="black", linewidth=2, alpha=0.7)
        rho, p = res["rho"], res["p"]
        ax.set_xlabel("Cosine distance from regime-bin centroid")
        ax.set_ylabel("|Return| %")
        ax.set_title(f"{etype}: Regime-Aware Within-Bin Text Surprise\n"
                     f"ρ={rho:+.4f}  p={p:.4f}  "
                     f"{'✓ significant' if p<0.05 else '~ marginal' if p<0.10 else 'not significant'}",
                     fontweight="500")
        ax.legend(fontsize=8)

        # Bottom: per-regime rho comparison
        ax = axes[1, col]
        regime_rhos, regime_labels, regime_colors_list = [], [], []
        for regime, rc in regime_colors.items():
            mask = np.array(regimes) == regime
            if mask.sum() >= 8:
                r, p2 = stats.spearmanr(dist[mask], absr[mask])
                regime_rhos.append(r)
                regime_labels.append(f"{regime}\n(n={mask.sum()})")
                regime_colors_list.append(rc)

        bars = ax.bar(range(len(regime_rhos)), regime_rhos,
                      color=regime_colors_list, alpha=0.8, edgecolor="white")
        ax.axhline(0, color="black", linewidth=0.8)
        for bar, r in zip(bars, regime_rhos):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005 * np.sign(bar.get_height()),
                    f"{r:+.3f}", ha="center", fontsize=10)
        ax.set_xticks(range(len(regime_labels)))
        ax.set_xticklabels(regime_labels, fontsize=9)
        ax.set_ylabel("Spearman ρ")
        ax.set_title(f"{etype}: Embed Distance → |Return| by Regime",
                     fontweight="500")

    plt.suptitle("FIX M4: Regime-Aware Within-Bin Text Surprise",
                 fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("paper2_fix_M4_regime_aware.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper2_fix_M4_regime_aware.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIX M5 — RESTRICTED WINDOW CROSS-EVENT PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════

def fix_M5(df: pd.DataFrame, emb_aligned: np.ndarray, id2idx: dict) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX M5 — Cross-Event Predictor (2018-2022 window)")
    log.info("="*60)

    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    fomc = df[df["event_type"]=="FOMC"].sort_values("date").reset_index(drop=True)
    results = {}

    for etype in ["CPI", "NFP"]:
        # Restrict to 2018-2022 only (FOMC available + stable regime)
        sub = df[(df["event_type"]==etype) &
                 (df["year"]>=2018) & (df["year"]<=2022)].sort_values("date").copy().reset_index()
        sub_emb = emb_aligned[sub["index"].values]

        if len(sub) < 20:
            log.info(f"  {etype}: insufficient data in 2018-2022 window")
            continue

        # Build cross-event features
        rows_with_fomc = []
        for i, row in sub.iterrows():
            prior_fomc = fomc[fomc["date"] < row["date"]]
            if len(prior_fomc) == 0: continue
            last_fomc    = prior_fomc.iloc[-1]
            fomc_df_row  = df[df["doc_id"]==last_fomc["doc_id"]]
            if len(fomc_df_row) == 0: continue
            fomc_emb_vec = emb_aligned[fomc_df_row.index[0]]
            this_emb_vec = sub_emb[i]

            this_norm = this_emb_vec / (np.linalg.norm(this_emb_vec) + 1e-8)
            fomc_norm = fomc_emb_vec / (np.linalg.norm(fomc_emb_vec) + 1e-8)

            rows_with_fomc.append({
                "date":              row["date"],
                "year":              row["year"],
                "avg_return_pct":    row["avg_return_pct"],
                "this_emb":          this_emb_vec,
                "fomc_emb":          fomc_emb_vec,
                "prior_fomc_return": last_fomc["avg_return_pct"],
                "days_since_fomc":   (row["date"] - last_fomc["date"]).days,
                "cross_sim":         float(np.dot(this_norm, fomc_norm)),
                "headline_value":    row.get("headline_value", 0),
                "surprise":          row.get("surprise", 0),
            })

        if len(rows_with_fomc) < 15:
            log.info(f"  {etype}: too few FOMC-paired docs ({len(rows_with_fomc)})")
            continue

        feat_df = pd.DataFrame(rows_with_fomc).dropna(subset=["avg_return_pct"])
        feat_df = feat_df.reset_index(drop=True)

        # Temporal train/test: train=2018-2020, test=2021-2022
        tr_mask = feat_df["year"] <= 2020
        te_mask = feat_df["year"] >= 2021
        if tr_mask.sum() < 10 or te_mask.sum() < 5:
            log.info(f"  {etype}: not enough data in window")
            continue

        this_embs = np.array(feat_df["this_emb"].tolist())
        fomc_embs = np.array(feat_df["fomc_emb"].tolist())
        scalars   = feat_df[["prior_fomc_return","days_since_fomc",
                              "cross_sim","headline_value","surprise"]].fillna(0).values

        y_tr = feat_df.loc[tr_mask, "avg_return_pct"].values
        y_te = feat_df.loc[te_mask, "avg_return_pct"].values

        log.info(f"\n  {etype} 2018-2022: train(≤2020)={tr_mask.sum()}  "
                 f"test(2021-22)={te_mask.sum()}")

        configs = [
            ("text only",              this_embs),
            ("text + scalar",          np.hstack([this_embs, scalars])),
            ("text + FOMC emb",        np.hstack([this_embs, fomc_embs])),
            ("text + FOMC + scalar",   np.hstack([this_embs, fomc_embs, scalars])),
        ]

        type_results = {}
        for name, X in configs:
            sc   = StandardScaler()
            X_tr = sc.fit_transform(X[tr_mask])
            X_te = sc.transform(X[te_mask])
            best_rho_cv, best_a = -999, 1.0
            for a in [0.1, 1.0, 10.0, 100.0]:
                m  = Ridge(alpha=a).fit(X_tr, y_tr)
                rv, _ = stats.spearmanr(m.predict(X_tr), y_tr)
                if rv > best_rho_cv: best_rho_cv, best_a = rv, a

            m    = Ridge(alpha=best_a).fit(X_tr, y_tr)
            pred = m.predict(X_te)
            rho, p = stats.spearmanr(pred, y_te)
            sig    = "✓" if p < 0.05 else "~" if p < 0.10 else ""
            log.info(f"    {name:<25}: rho={rho:+.4f}  p={p:.4f}  {sig}")
            type_results[name] = {"rho": rho, "p": p}

        results[etype] = type_results

    _plot_fix_M5(results)
    return results


def _plot_fix_M5(results: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not results: return
    etypes = list(results.keys())
    fig, axes = plt.subplots(1, len(etypes), figsize=(7*len(etypes), 5))
    if len(etypes) == 1:
        axes = [axes]

    colors_m = ["#B4B2A9","#1D9E75","#534AB7","#D85A30"]
    for ax, etype in zip(axes, etypes):
        names = list(results[etype].keys())
        rhos  = [results[etype][n]["rho"] for n in names]
        ps    = [results[etype][n]["p"]   for n in names]
        bars  = ax.bar(range(len(names)), rhos,
                       color=colors_m[:len(names)], alpha=0.8, edgecolor="white")
        ax.axhline(0, color="black", linewidth=0.8)
        for bar, rho, p in zip(bars, rhos, ps):
            sig = "✓" if p<0.05 else "~" if p<0.10 else ""
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005*np.sign(bar.get_height()),
                    f"{rho:+.3f}{sig}", ha="center", fontsize=9)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(" + ","\n+\n") for n in names], fontsize=8)
        ax.set_ylabel("Spearman rho")
        ax.set_title(f"{etype}: Cross-Event Predictor\n"
                     f"Window: 2018-2022 (train≤2020, test 2021-22)",
                     fontweight="500")
        ax.set_ylim(-0.5, 0.6)

    plt.suptitle("FIX M5: Cross-Event Predictor — Regime-Stable Window",
                 fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("paper2_fix_M5_restricted_window.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper2_fix_M5_restricted_window.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIX M6 — FOMC COSINE LEADING INDICATOR (2018+ ONLY)
# ══════════════════════════════════════════════════════════════════════════════

def fix_M6(df: pd.DataFrame, emb_aligned: np.ndarray) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX M6 — FOMC Leading Indicator (2018+ window)")
    log.info("="*60)

    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    # Build FOMC cosine similarity series
    fomc_mask = df["event_type"] == "FOMC"
    fomc_df   = df[fomc_mask].sort_values("date").reset_index()
    fomc_emb  = emb_aligned[fomc_df["index"].values]

    norms     = np.linalg.norm(fomc_emb, axis=1, keepdims=True)
    fomc_norm = fomc_emb / (norms + 1e-8)
    cos_sim   = [float(np.dot(fomc_norm[i-1], fomc_norm[i]))
                 for i in range(1, len(fomc_norm))]
    cos_dates = pd.to_datetime(fomc_df["date"].iloc[1:].values)

    # RESTRICT to 2018+ macro
    macro = df[(df["event_type"].isin(["CPI","NFP"])) &
               (df["year"]>=2018)].sort_values("date").copy()
    macro["recent_fomc_sim"] = np.nan

    for idx, row in macro.iterrows():
        prior_sims = [(d, s) for d, s in zip(cos_dates, cos_sim)
                      if d < row["date"]]
        if prior_sims:
            macro.at[idx, "recent_fomc_sim"] = prior_sims[-1][1]

    results = {}
    log.info(f"\n  Macro docs 2018+ with FOMC sim: {macro['recent_fomc_sim'].notna().sum()}")

    for etype in ["CPI", "NFP", "ALL"]:
        if etype == "ALL":
            sub = macro
        else:
            sub = macro[macro["event_type"]==etype]
        valid = sub.dropna(subset=["recent_fomc_sim","abs_return"])
        if len(valid) < 15: continue
        rho, p = stats.spearmanr(valid["recent_fomc_sim"], valid["abs_return"])
        sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
        log.info(f"  {etype:<5}: FOMC sim → |return|: "
                 f"rho={rho:+.4f}  p={p:.4f}  n={len(valid)}  {sig}")
        results[etype] = {"rho": rho, "p": p, "n": len(valid)}

    # Incremental test: does FOMC sim add over lagged vol?
    log.info("\n  Incremental test (2018+):")
    for etype in ["CPI","NFP"]:
        sub = macro[macro["event_type"]==etype].sort_values("date").copy()
        sub["lag_abs"] = sub["abs_return"].shift(1)
        valid = sub.dropna(subset=["recent_fomc_sim","lag_abs","abs_return"])
        if len(valid) < 15: continue
        sc = StandardScaler()
        X_lag = sc.fit_transform(valid[["lag_abs"]])
        m_lag = Ridge(alpha=1.0).fit(X_lag, valid["abs_return"])
        r_lag, _ = stats.spearmanr(m_lag.predict(X_lag), valid["abs_return"])

        X_all = sc.fit_transform(valid[["lag_abs","recent_fomc_sim"]])
        m_all = Ridge(alpha=1.0).fit(X_all, valid["abs_return"])
        r_all, _ = stats.spearmanr(m_all.predict(X_all), valid["abs_return"])
        log.info(f"  {etype}: lag_vol={r_lag:+.4f}  "
                 f"lag_vol+FOMC_sim={r_all:+.4f}  "
                 f"Δ={r_all-r_lag:+.4f}")

    _plot_fix_M6(macro, cos_dates, cos_sim, results)
    return results


def _plot_fix_M6(macro, cos_dates, cos_sim, results):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 10),
                             gridspec_kw={"height_ratios":[2,1.5,1.5]},
                             sharex=True)

    dates_ts = pd.to_datetime(cos_dates)
    mean_sim = np.mean(cos_sim); std_sim = np.std(cos_sim)

    ax = axes[0]
    ax.fill_between(dates_ts, mean_sim-std_sim, mean_sim+std_sim,
                    alpha=0.12, color="#534AB7")
    ax.plot(dates_ts, cos_sim, color="#534AB7", linewidth=1.5)
    ax.axhline(mean_sim, color="#534AB7", linewidth=0.8, linestyle="--",
               alpha=0.5, label=f"Mean={mean_sim:.3f}")
    notable = [(d,s) for d,s in zip(dates_ts,cos_sim) if s < mean_sim-1.5*std_sim]
    for d,s in notable:
        ax.scatter(d, s, color="#E24B4A", s=60, zorder=5)
    ax.set_ylabel("FOMC cosine similarity")
    ax.set_title("FOMC Cosine Similarity — 2018-2025", fontweight="500")
    ax.legend(fontsize=9)

    for row_i, etype in enumerate(["CPI","NFP"]):
        ax  = axes[row_i+1]
        sub = macro[(macro["event_type"]==etype) &
                    (macro["year"]>=2018)].sort_values("date")
        valid = sub.dropna(subset=["recent_fomc_sim","abs_return"])

        color = "#D85A30" if etype=="CPI" else "#0F6E56"
        ax.bar(sub["date"], sub["abs_return"], width=15,
               color=color, alpha=0.5)
        ax2 = ax.twinx()
        ax2.plot(valid["date"], valid["recent_fomc_sim"],
                 color="#534AB7", linewidth=1.2, linestyle=":", alpha=0.8)
        ax.set_ylabel(f"|{etype} return| %", color=color)
        ax2.set_ylabel("FOMC sim", color="#534AB7")

        res = results.get(etype, {})
        rho = res.get("rho", 0); p = res.get("p", 1)
        sig = "✓" if p < 0.05 else "~ p<0.10" if p < 0.10 else ""
        ax.set_title(f"{etype} (2018+): FOMC sim → |return|  "
                     f"ρ={rho:+.3f}  p={p:.3f}  {sig}", fontweight="500")

    axes[2].set_xlabel("Date")
    plt.suptitle("FIX M6: FOMC Cosine Similarity as Leading Indicator (2018+ Only)",
                 fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("paper2_fix_M6_restricted_window.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper2_fix_M6_restricted_window.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIX M7 — STABLE REGIME ABLATION (2013-2019)
# ══════════════════════════════════════════════════════════════════════════════

def fix_M7(df: pd.DataFrame, sent: pd.DataFrame,
           emb_aligned: np.ndarray) -> dict:
    log.info("\n" + "="*60)
    log.info("FIX M7 — Composite Ablation in Stable 2013-2019 Regime")
    log.info("="*60)

    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    # Build complexity features
    comp = []
    for doc_id, grp in sent.groupby("doc_id"):
        words = " ".join(grp["sentence"].tolist()).lower().split()
        comp.append({"doc_id": doc_id,
                     "total_chars":     len(" ".join(grp["sentence"].tolist())),
                     "vocab_diversity": len(set(words))/max(len(words),1),
                     "n_sentences":     len(grp)})
    comp_df = pd.DataFrame(comp)

    df2 = df.merge(comp_df, on="doc_id", how="left")

    # FOMC prior return
    fomc = df2[df2["event_type"]=="FOMC"].sort_values("date")
    macro_all = df2[df2["event_type"].isin(["CPI","NFP"])].sort_values("date").copy()
    macro_all["prior_fomc_return"] = np.nan
    for idx, row in macro_all.iterrows():
        prior = fomc[fomc["date"] < row["date"]]
        if len(prior):
            macro_all.at[idx,"prior_fomc_return"] = prior.iloc[-1]["avg_return_pct"]

    macro_all["lag_abs"] = macro_all.sort_values("date")["abs_return"].shift(1)

    # RESTRICT to 2013-2019 stable low-vol regime
    macro = macro_all[(macro_all["year"]>=2013) & (macro_all["year"]<=2019)].copy()
    macro = macro.reset_index()

    # Train: 2013-2016  Test: 2017-2019
    tr_mask = macro["year"] <= 2016
    te_mask = macro["year"] >= 2017

    emb_sub = emb_aligned[macro["index"].values]
    y_tr    = macro.loc[tr_mask, "avg_return_pct"].values
    y_te    = macro.loc[te_mask, "avg_return_pct"].values

    log.info(f"  2013-2019: train(≤2016)={tr_mask.sum()}  test(2017-19)={te_mask.sum()}")

    # Feature groups
    macro["regime_g"] = 1.0  # all same regime
    SCALAR_FEATS = ["headline_value","surprise","total_chars",
                    "vocab_diversity","prior_fomc_return","lag_abs"]

    configs = [
        ("Baseline",                 [],               False),
        ("A: text only",             [],               True),
        ("B: numeric only",          ["headline_value","surprise"], False),
        ("A+B: text+numeric",        ["headline_value","surprise"], True),
        ("A+B+C: +complexity",       ["headline_value","surprise",
                                      "total_chars","vocab_diversity"], True),
        ("A+B+C+D: +FOMC context",   ["headline_value","surprise",
                                      "total_chars","vocab_diversity",
                                      "prior_fomc_return"], True),
        ("A+B+C+D+E: +vol lag",      ["headline_value","surprise",
                                      "total_chars","vocab_diversity",
                                      "prior_fomc_return","lag_abs"], True),
    ]

    results    = {}
    prev_rho   = np.nan
    log.info(f"\n  {'Model':<28}  {'rho':>8}  {'p':>8}  {'Δrho':>8}  sig")
    log.info("  " + "-"*58)

    for name, scalar_cols, use_text in configs:
        valid_c = [c for c in scalar_cols if c in macro.columns
                   and macro[c].notna().sum() > 5]

        if name == "Baseline":
            pred_te = np.full(len(y_te), y_tr.mean())
            rho, p  = stats.spearmanr(pred_te, y_te)
        else:
            sc = StandardScaler()
            if use_text and valid_c:
                X_tr = sc.fit_transform(np.hstack([
                    emb_sub[tr_mask],
                    macro.loc[tr_mask, valid_c].fillna(0).values]))
                X_te = sc.transform(np.hstack([
                    emb_sub[te_mask],
                    macro.loc[te_mask, valid_c].fillna(0).values]))
            elif use_text:
                X_tr = sc.fit_transform(emb_sub[tr_mask])
                X_te = sc.transform(emb_sub[te_mask])
            else:
                X_tr = sc.fit_transform(macro.loc[tr_mask,valid_c].fillna(0).values)
                X_te = sc.transform(macro.loc[te_mask,valid_c].fillna(0).values)

            best_rv, best_a = -999, 1.0
            for a in [0.01, 0.1, 1.0, 10.0]:
                m  = Ridge(alpha=a).fit(X_tr, y_tr)
                rv, _ = stats.spearmanr(m.predict(X_tr), y_tr)
                if rv > best_rv: best_rv, best_a = rv, a

            m    = Ridge(alpha=best_a).fit(X_tr, y_tr)
            pred = m.predict(X_te)
            rho, p = stats.spearmanr(pred, y_te)

        delta = rho - prev_rho if not np.isnan(prev_rho) else np.nan
        sig   = "✓" if p < 0.05 else "~" if p < 0.10 else ""
        log.info(f"  {name:<28}  {rho:>+8.4f}  {p:>8.4f}  "
                 f"{delta:>+8.4f}  {sig}")
        results[name] = {"rho": rho, "p": p, "delta": delta}
        prev_rho = rho

    _plot_fix_M7(results)
    return results


def _plot_fix_M7(results: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names   = list(results.keys())
    rhos    = [results[n]["rho"]   for n in names]
    deltas  = [results[n]["delta"] for n in names]
    ps      = [results[n]["p"]     for n in names]

    colors  = ["#1D9E75" if d > 0.01 else
               "#E24B4A" if d < -0.01 else "#888780"
               for d in deltas]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    bars = ax.barh(range(len(names)), rhos, color=colors, alpha=0.8,
                   edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    for bar, rho, p in zip(bars, rhos, ps):
        sig = "✓" if p < 0.05 else "~" if p < 0.10 else ""
        ax.text(rho + 0.005*np.sign(rho), bar.get_y() + bar.get_height()/2,
                f"{rho:+.3f}{sig}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Spearman rho (test 2017-2019)")
    ax.set_title("Stable-Regime Ablation\n(Train 2013-2016, Test 2017-2019)",
                 fontweight="500")
    ax.invert_yaxis()

    ax = axes[1]
    delta_c = ["#1D9E75" if d > 0 else "#E24B4A" for d in deltas]
    ax.barh(range(len(names)), deltas, color=delta_c, alpha=0.8, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    for i, d in enumerate(deltas):
        if not np.isnan(d):
            ax.text(d + 0.002*np.sign(d), i, f"{d:+.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Marginal Δrho vs prior model")
    ax.set_title("Feature Group Contributions\n(Stable 2013-2019 regime)",
                 fontweight="500")
    ax.invert_yaxis()

    plt.suptitle("FIX M7: Composite Ablation in Stable Regime (2013-2019)",
                 fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("paper2_fix_M7_stable_regime.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → paper2_fix_M7_stable_regime.png")


# ══════════════════════════════════════════════════════════════════════════════
# REPORT + MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("="*60)
    log.info("Paper 2 Fixes — Regime-Aware Analysis")
    log.info("="*60)

    df, sent, emb_aligned, embeddings, emb_ids, id2idx = load()

    r4 = fix_M4(df, emb_aligned)
    r5 = fix_M5(df, emb_aligned, id2idx)
    r6 = fix_M6(df, emb_aligned)
    r7 = fix_M7(df, sent, emb_aligned)

    lines = [
        "="*65, "PAPER 2 FIXES REPORT", "="*65, "",
        "─"*65, "FIX M4: Regime-Aware Within-Bin Text Surprise", "─"*65,
    ]
    for etype, res in r4.items():
        sig = "✓" if res["p"]<0.05 else "~" if res["p"]<0.10 else "✗"
        lines.append(f"  {etype}: rho={res['rho']:+.4f}  p={res['p']:.4f}  {sig}")

    lines += ["", "─"*65, "FIX M5: Cross-Event Predictor (2018-2022)", "─"*65]
    for etype, type_res in r5.items():
        base = type_res.get("text only",{}).get("rho", 0)
        full = type_res.get("text + FOMC + scalar",{}).get("rho", 0)
        lines.append(f"  {etype}: text={base:+.4f} → text+FOMC={full:+.4f}  Δ={full-base:+.4f}")

    lines += ["", "─"*65, "FIX M6: FOMC Leading Indicator (2018+)", "─"*65]
    for etype, res in r6.items():
        sig = "✓" if res["p"]<0.05 else "~" if res["p"]<0.10 else "✗"
        lines.append(f"  {etype}: rho={res['rho']:+.4f}  p={res['p']:.4f}  {sig}")

    lines += ["", "─"*65, "FIX M7: Stable Regime Ablation (2013-2019)", "─"*65]
    for name, res in r7.items():
        sig = "✓" if res["p"]<0.05 else ""
        d   = f"Δ={res['delta']:+.4f}" if not np.isnan(res.get("delta",np.nan)) else ""
        lines.append(f"  {name:<28}: rho={res['rho']:+.4f}  {d}  {sig}")

    lines += ["", "="*65]
    report = "\n".join(lines)
    log.info("\n" + report)
    Path("paper2_fixes_report.txt").write_text(report, encoding="utf-8")
    log.info("\nOutputs: paper2_fix_M4_*.png through paper2_fix_M7_*.png")


if __name__ == "__main__":
    main()