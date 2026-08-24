"""
figure_finalization.py
=======================
Rebuilds all 8 key paper figures at publication quality:
  - 300 DPI
  - Okabe-Ito color-blind safe palette
  - IEEE two-column compatible sizing (7in max width)
  - 9-10pt fonts at final print size
  - Clean spines, consistent style

Paper 1 figures:
  fig1_rolling_momentum.pdf/png   — Lead figure: episodic FOMC momentum
  fig2_tsne_embedding.pdf/png     — t-SNE event type separation
  fig3_fomc_cosine.pdf/png        — FOMC cosine similarity
  fig4_cross_event.pdf/png        — Cross-event momentum pre/post 2020
  fig5_granger.pdf/png            — CPI Granger causality

Paper 2 figures:
  fig6_ablation.pdf/png           — Feature ablation study
  fig7_fomc_vocab.pdf/png         — FOMC hawkish/dovish vocabulary
  fig8_vocab_shift.pdf/png        — Pre/post 2020 vocabulary shift

INPUT FILES:
  documents_with_consensus.csv
  training_dataset.csv

OUTPUTS: All figures saved as both .png (300dpi) and .pdf (vector)
"""

import warnings, logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── PUBLICATION STYLE ─────────────────────────────────────────────────────────

# Okabe-Ito color-blind safe palette
OI = {
    "orange":    "#E69F00",
    "sky":       "#56B4E9",
    "green":     "#009E73",
    "yellow":    "#F0E442",
    "blue":      "#0072B2",
    "vermillion":"#D55E00",
    "purple":    "#CC79A7",
    "black":     "#000000",
    "gray":      "#999999",
}

# Event type colors
EC = {"FOMC": OI["blue"], "CPI": OI["vermillion"], "NFP": OI["green"]}

# Regime colors
RC = {
    "GFC":       OI["purple"],
    "Low-vol":   OI["green"],
    "COVID":     OI["orange"],
    "Post-COVID":OI["sky"],
}

def pub_style():
    """Apply publication-quality matplotlib settings."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    plt.rcParams.update({
        "font.family":       "serif",
        "font.serif":        ["Times New Roman", "DejaVu Serif"],
        "font.size":         9,
        "axes.titlesize":    9,
        "axes.labelsize":    9,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.fontsize":   7.5,
        "figure.dpi":        300,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth":   1.4,
        "patch.linewidth":   0.8,
        "figure.constrained_layout.use": True,
    })


def save_fig(fig, name: str):
    """Save as both PNG and PDF."""
    for ext in [".png", ".pdf"]:
        fig.savefig(f"pub_{name}{ext}", dpi=300, bbox_inches="tight")
    log.info(f"  Saved → pub_{name}.png / .pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)


# ── DATA LOADING ──────────────────────────────────────────────────────────────

def load_data():
    df   = pd.read_csv("documents_with_consensus.csv")
    sent = pd.read_csv("training_dataset.csv")
    df["date"]       = pd.to_datetime(df["date"])
    df["year"]       = df["date"].dt.year
    df["abs_return"] = df["avg_return_pct"].abs()

    # Build prior FOMC return
    fomc  = df[df["event_type"]=="FOMC"].sort_values("date")
    macro = df[df["event_type"].isin(["CPI","NFP"])].sort_values("date").copy()
    macro["prior_fomc_return"] = np.nan
    for idx, row in macro.iterrows():
        prior = fomc[fomc["date"] < row["date"]]
        if len(prior):
            macro.at[idx,"prior_fomc_return"] = prior.iloc[-1]["avg_return_pct"]

    # Doc texts
    doc_texts = (sent.groupby("doc_id")["sentence"]
                     .apply(" ".join).reset_index()
                     .rename(columns={"sentence":"text"}))
    docs = df.merge(doc_texts, on="doc_id", how="inner")

    return df, sent, docs, macro


# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — Rolling Momentum (Lead Figure)
# ══════════════════════════════════════════════════════════════════════════════

def fig1_rolling_momentum(macro: pd.DataFrame):
    log.info("  Fig 1: Rolling Momentum")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    pub_style()

    WINDOW = 24
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)

    policy_events = [
        ("2020-03", "COVID\nQE",       OI["purple"],    "left"),
        ("2021-11", "Taper\nstarts",   OI["orange"],    "left"),
        ("2022-03", "First\nhike",     OI["vermillion"],"left"),
        ("2023-07", "Rate\npeak",      OI["vermillion"],"left"),
        ("2024-09", "First\ncut",      OI["green"],     "left"),
    ]

    sig_thresh = 0.26  # min |ρ| for p<0.05 at n=24

    for ax, etype, color in zip(axes, ["CPI","NFP"], [EC["CPI"], EC["NFP"]]):
        sub = macro[macro["event_type"]==etype].sort_values("date").reset_index(drop=True)
        x, y = sub["prior_fomc_return"].values, sub["avg_return_pct"].values
        dts  = pd.to_datetime(sub["date"].values)

        rows = []
        for i in range(WINDOW, len(sub)+1):
            xi, yi = x[i-WINDOW:i], y[i-WINDOW:i]
            rho, p = stats.spearmanr(xi, yi)
            rows.append({"date": dts[i-1], "rho": rho, "p": p})
        df_r = pd.DataFrame(rows)

        # Significance shading
        ax.fill_between(df_r["date"], df_r["rho"],
                        where=df_r["p"] < 0.05, alpha=0.28, color=color,
                        label="$p<0.05$")
        ax.fill_between(df_r["date"], df_r["rho"],
                        where=(df_r["p"] < 0.10) & (df_r["p"] >= 0.05),
                        alpha=0.12, color=color, label="$p<0.10$")
        ax.plot(df_r["date"], df_r["rho"], color=color,
                linewidth=1.6, zorder=3)

        ax.axhline(0,            color="black", linewidth=0.7, zorder=2)
        ax.axhline( sig_thresh,  color=OI["gray"], linewidth=0.7,
                    linestyle=":", alpha=0.7)
        ax.axhline(-sig_thresh,  color=OI["gray"], linewidth=0.7,
                    linestyle=":", alpha=0.7, label="Sig. threshold")

        # Policy event markers
        for d_str, label, ec, ha in policy_events:
            d = pd.Timestamp(d_str)
            if df_r["date"].min() < d < df_r["date"].max():
                ax.axvline(d, color=ec, linewidth=0.8, linestyle="--",
                           alpha=0.55, zorder=1)
                ypos = 0.87 if ax == axes[0] else 0.87
                ax.text(d, ax.get_ylim()[1]*ypos if ax.get_ylim()[1]>0 else 0.78,
                        label, fontsize=6, color=ec,
                        ha="center", va="top", rotation=0,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                                  alpha=0.8, edgecolor=ec, linewidth=0.4))

        peak = df_r.loc[df_r["rho"].abs().idxmax()]
        ax.annotate(f"$\\rho={peak['rho']:.2f}$",
                    xy=(peak["date"], peak["rho"]),
                    xytext=(15, 12 if peak["rho"] < 0 else -12),
                    textcoords="offset points",
                    fontsize=7.5, color=color,
                    arrowprops=dict(arrowstyle="->", color=color,
                                    lw=0.8, shrinkA=2, shrinkB=2))

        ax.set_ylabel(f"$\\rho$ (FOMC$\\to${etype})", fontsize=9)
        ax.set_ylim(-0.85, 0.92)
        label_text = (f"FOMC $\\to$ CPI" if etype=="CPI"
                      else f"FOMC $\\to$ NFP")
        ax.set_title(f"({chr(96+list(['CPI','NFP']).index(etype)+1)}) {label_text}",
                     loc="left", fontsize=9, fontweight="bold")
        ax.legend(fontsize=7, ncol=3, loc="upper left",
                  framealpha=0.7, edgecolor="none")

    axes[1].set_xlabel("Date (end of rolling window)", fontsize=9)
    fig.suptitle(
        "Rolling 24-Event Cross-Event Momentum: FOMC Day Returns Predict "
        "Subsequent CPI and NFP Reactions",
        fontsize=9, fontweight="bold", y=1.01)

    save_fig(fig, "fig1_rolling_momentum")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 — t-SNE Embedding Space
# ══════════════════════════════════════════════════════════════════════════════

def fig2_tsne(df: pd.DataFrame):
    log.info("  Fig 2: t-SNE")
    try:
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler
        import numpy as np
    except ImportError:
        log.warning("  Skipping Fig 2 (needs sklearn)")
        return

    # Load embeddings if available
    emb_path = Path("finbert_embeddings.npz")
    if not emb_path.exists():
        log.warning("  Skipping Fig 2 — finbert_embeddings.npz not found")
        return

    pub_style()
    npz  = np.load(emb_path, allow_pickle=True)
    embs = npz["embeddings"]
    ids  = npz["doc_ids"].astype(int)
    id2i = {d: i for i, d in enumerate(ids)}

    # Align to df
    aligned = np.zeros((len(df), embs.shape[1]))
    for ri, did in enumerate(df["doc_id"]):
        idx = id2i.get(int(did), -1)
        if idx != -1: aligned[ri] = embs[idx]

    sc     = StandardScaler()
    tsne   = TSNE(n_components=2, perplexity=30, max_iter=1000,
                  random_state=42, n_jobs=-1)
    coords = tsne.fit_transform(sc.fit_transform(aligned))
    df2    = df.copy()
    df2["tx"], df2["ty"] = coords[:,0], coords[:,1]

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for etype in ["FOMC","CPI","NFP"]:
        m = df2["event_type"]==etype
        ax.scatter(df2.loc[m,"tx"], df2.loc[m,"ty"],
                   c=EC[etype], label=etype, alpha=0.60, s=8,
                   linewidths=0, rasterized=True)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title("FinBERT Embedding Space\n(by Event Type, ANOVA $p=0.012$)",
                 fontsize=9, fontweight="bold")
    ax.legend(markerscale=2, framealpha=0.8, edgecolor="none")
    save_fig(fig, "fig2_tsne_embedding")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — FOMC Cosine Similarity
# ══════════════════════════════════════════════════════════════════════════════

def fig3_fomc_cosine(df: pd.DataFrame):
    log.info("  Fig 3: FOMC Cosine Similarity")
    emb_path = Path("finbert_embeddings.npz")
    if not emb_path.exists():
        log.warning("  Skipping Fig 3 — embeddings not found")
        return

    import matplotlib.pyplot as plt
    pub_style()

    npz  = np.load(emb_path, allow_pickle=True)
    embs = npz["embeddings"]
    ids  = npz["doc_ids"].astype(int)
    id2i = {d: i for i, d in enumerate(ids)}

    aligned = np.zeros((len(df), embs.shape[1]))
    for ri, did in enumerate(df["doc_id"]):
        idx = id2i.get(int(did), -1)
        if idx != -1: aligned[ri] = embs[idx]

    fomc_mask = df["event_type"] == "FOMC"
    fomc_df   = df[fomc_mask].sort_values("date").reset_index()
    fomc_emb  = aligned[fomc_df["index"].values]
    norms     = np.linalg.norm(fomc_emb, axis=1, keepdims=True)
    fomc_norm = fomc_emb / (norms + 1e-8)
    cos_sim   = [float(np.dot(fomc_norm[i-1], fomc_norm[i]))
                 for i in range(1, len(fomc_norm))]
    cos_dates = pd.to_datetime(fomc_df["date"].iloc[1:].values)

    mean_s = np.mean(cos_sim); std_s = np.std(cos_sim)
    notable = [(d, s) for d, s in zip(cos_dates, cos_sim)
               if s < mean_s - 1.5*std_s]

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.0),
                             gridspec_kw={"height_ratios":[3,1]},
                             sharex=True)

    ax = axes[0]
    ax.fill_between(cos_dates, mean_s-std_s, mean_s+std_s,
                    alpha=0.12, color=EC["FOMC"])
    ax.plot(cos_dates, cos_sim, color=EC["FOMC"], linewidth=1.4)
    ax.axhline(mean_s, color=EC["FOMC"], linewidth=0.7,
               linestyle="--", alpha=0.6,
               label=f"Mean $= {mean_s:.3f}$")
    for d, s in notable:
        ax.scatter(d, s, color=OI["vermillion"], s=30, zorder=5)

    inflections = [
        ("2019-01","Jan '19\n'Patient'",  OI["orange"]),
        ("2020-03","Mar '20\nCOVID QE",   OI["vermillion"]),
        ("2022-03","Mar '22\nFirst hike",  OI["vermillion"]),
        ("2023-07","Jul '23\nRate peak",   OI["purple"]),
    ]
    for d_str, label, ec in inflections:
        d = pd.Timestamp(d_str)
        if cos_dates.min() < d < cos_dates.max():
            ax.axvline(d, color=ec, linewidth=0.8, linestyle=":", alpha=0.6)
            ax.text(d, mean_s+std_s*1.05, label, fontsize=6, color=ec,
                    ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                              alpha=0.8, edgecolor=ec, linewidth=0.3))

    ax.set_ylabel("Cosine similarity")
    ax.set_title("FOMC Statement Cosine Similarity: Policy Regime Detection",
                 fontsize=9, fontweight="bold")
    ax.legend(fontsize=7.5)
    ax.set_ylim(0.62, 1.03)

    # Return subplot
    ax2 = axes[1]
    fomc_ret = fomc_df.iloc[1:][["date","avg_return_pct"]].copy()
    pos = fomc_ret[fomc_ret["avg_return_pct"] > 0]
    neg = fomc_ret[fomc_ret["avg_return_pct"] < 0]
    ax2.bar(pd.to_datetime(pos["date"]), pos["avg_return_pct"],
            color=OI["green"], alpha=0.7, width=18)
    ax2.bar(pd.to_datetime(neg["date"]), neg["avg_return_pct"],
            color=OI["vermillion"], alpha=0.7, width=18)
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.set_ylabel("Return (%)", fontsize=8)
    ax2.set_xlabel("Date")

    save_fig(fig, "fig3_fomc_cosine")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 4 — Cross-Event Momentum Pre/Post 2020
# ══════════════════════════════════════════════════════════════════════════════

def fig4_cross_event(macro: pd.DataFrame):
    log.info("  Fig 4: Cross-Event Momentum")
    import matplotlib.pyplot as plt
    pub_style()

    macro2 = macro.dropna(subset=["prior_fomc_return","avg_return_pct"]).copy()
    periods = [("Pre-2020", 2008, 2019), ("Post-2020", 2020, 2030)]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8))

    for col, (label, y1, y2) in enumerate(periods):
        ax  = axes[col]
        sub = macro2[(macro2["year"]>=y1) & (macro2["year"]<=y2)]
        for etype in ["CPI","NFP"]:
            e = sub[sub["event_type"]==etype]
            ax.scatter(e["prior_fomc_return"], e["avg_return_pct"],
                       c=EC[etype], alpha=0.45, s=12,
                       label=etype, linewidths=0, rasterized=True)
            if len(e) >= 5:
                m, b = np.polyfit(e["prior_fomc_return"], e["avg_return_pct"], 1)
                xs   = np.linspace(e["prior_fomc_return"].min(),
                                   e["prior_fomc_return"].max(), 50)
                ax.plot(xs, m*xs+b, color=EC[etype], linewidth=1.3, alpha=0.85)

        ax.axhline(0, color="black", linewidth=0.6)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_xlabel("Prior FOMC return (%)")
        ax.set_ylabel("Subsequent macro return (%)" if col==0 else "")
        ax.set_title(f"({chr(97+col)}) {label}", fontsize=9, fontweight="bold")
        if col == 0:
            ax.legend(fontsize=7, markerscale=1.5, framealpha=0.7,
                      edgecolor="none")

    # Right panel: summary bars
    ax = axes[2]
    windows = ["Full\n(2008–26)", "Pre-2020\n(2008–19)", "Post-2020\n(2020–26)"]
    y_ranges = [(2008,2030), (2008,2019), (2020,2030)]
    w = 0.32
    xs = np.arange(3)
    for di, etype in enumerate(["CPI","NFP"]):
        rhos, ps = [], []
        for y1, y2 in y_ranges:
            e = macro2[(macro2["event_type"]==etype) &
                       (macro2["year"]>=y1) & (macro2["year"]<=y2)]
            r, p = stats.spearmanr(e["prior_fomc_return"],
                                    e["avg_return_pct"])
            rhos.append(r); ps.append(p)
        offset = (di - 0.5) * w
        bars   = ax.bar(xs + offset, rhos, w, color=EC[etype],
                        alpha=0.8, label=etype, edgecolor="white")
        for bar, p in zip(bars, ps):
            if p < 0.05:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.005*np.sign(bar.get_height()),
                        "✓", ha="center", fontsize=7.5, color="black")

    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(xs); ax.set_xticklabels(windows, fontsize=7.5)
    ax.set_ylabel("Spearman $\\rho$")
    ax.set_title("(c) Summary by Period", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, framealpha=0.7, edgecolor="none")

    fig.suptitle("Cross-Event Momentum: FOMC Sentiment Predicts "
                 "Subsequent CPI/NFP Reactions",
                 fontsize=9, fontweight="bold", y=1.02)
    save_fig(fig, "fig4_cross_event")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 5 — CPI Granger Causality
# ══════════════════════════════════════════════════════════════════════════════

def fig5_granger(df: pd.DataFrame):
    log.info("  Fig 5: Granger Causality")
    import matplotlib.pyplot as plt
    from numpy.linalg import lstsq
    from scipy.stats import chi2
    pub_style()

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))

    for row, etype in enumerate(["CPI","NFP"]):
        sub = df[df["event_type"]==etype].sort_values("date").reset_index(drop=True)
        sub["abs_ret"] = sub["abs_return"]
        for lag in [1,2,3]: sub[f"lag{lag}"] = sub["abs_ret"].shift(lag)
        sub  = sub.dropna()
        n    = len(sub)
        color = EC[etype]

        # ACF
        ax  = axes[row, 0]
        lags = range(1, 7)
        acs  = [sub["abs_ret"].autocorr(lag=l) for l in lags]
        ci   = 2 / np.sqrt(n)
        ax.bar(lags, acs, color=color, alpha=0.8, edgecolor="white")
        ax.axhline( ci, color="navy", linewidth=1.0, linestyle="--",
                    alpha=0.7, label=f"$\\pm 2/\\sqrt{{n}}={ci:.3f}$")
        ax.axhline(-ci, color="navy", linewidth=1.0, linestyle="--", alpha=0.7)
        ax.axhline(0, color="black", linewidth=0.6)

        Q  = n*(n+2)*sum((r**2)/(n-h) for h, r in enumerate(acs, 1))
        p_lb = 1 - chi2.cdf(Q, df=6)
        ax.set_xlabel("Lag (events)")
        ax.set_ylabel("Autocorrelation")
        ax.set_title(f"({chr(97+row*2)}) {etype}: |Return| ACF\n"
                     f"Ljung-Box $Q(6)$: $p={p_lb:.4f}$"
                     f"{'$^{{**}}$' if p_lb<0.01 else '$^*$' if p_lb<0.05 else ''}",
                     fontsize=9, fontweight="bold")
        ax.legend(fontsize=7.5)

        # Granger test
        ax2 = axes[row, 1]
        y   = sub["abs_ret"].values
        X_r = np.column_stack([np.ones(n), sub["lag2"].values, sub["lag3"].values])
        b_r, _, _, _ = lstsq(X_r, y, rcond=None)
        RSS_r = np.sum((y - X_r@b_r)**2)
        X_u = np.column_stack([np.ones(n), sub["lag1"].values,
                               sub["lag2"].values, sub["lag3"].values])
        b_u, _, _, _ = lstsq(X_u, y, rcond=None)
        RSS_u = np.sum((y - X_u@b_u)**2)

        F_stat = ((RSS_r - RSS_u)/1) / (RSS_u/(n-4))
        p_gc   = 1 - stats.f.cdf(F_stat, 1, n-4)

        bars = ax2.bar(["Without\nlag-1\n(restricted)", "With\nlag-1\n(unrestricted)"],
                       [RSS_r, RSS_u],
                       color=[OI["gray"], color], alpha=0.8, edgecolor="white")
        for bar, val in zip(bars, [RSS_r, RSS_u]):
            ax2.text(bar.get_x() + bar.get_width()/2,
                     val * 0.97, f"{val:.0f}",
                     ha="center", va="top", fontsize=8.5,
                     color="white", fontweight="bold")

        sig_str = ("$^{**}$" if p_gc < 0.01 else
                   "$^*$"    if p_gc < 0.05 else
                   "$^\\dagger$" if p_gc < 0.10 else "")
        ax2.set_ylabel("Residual Sum of Squares")
        ax2.set_title(f"({chr(98+row*2)}) {etype}: Granger Test\n"
                      f"$F={F_stat:.2f}$, $p={p_gc:.4f}${sig_str}",
                      fontsize=9, fontweight="bold")

    fig.suptitle("Volatility Clustering: Granger Causality in "
                 "CPI and NFP Banking Sector Returns",
                 fontsize=9, fontweight="bold", y=1.01)
    save_fig(fig, "fig5_granger")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 6 — Ablation Study
# ══════════════════════════════════════════════════════════════════════════════

def fig6_ablation():
    log.info("  Fig 6: Ablation Study")
    import matplotlib.pyplot as plt
    pub_style()

    # Results from paper2_fix_M7 (hardcoded from confirmed run)
    names = ["Baseline", "A: text only", "B: numeric only",
             "A+B: text+numeric", "A+B+C: +complexity",
             "A+B+C+D: +FOMC ctx", "A+B+C+D+E: +vol lag"]
    rhos   = [np.nan, -0.249, +0.219, -0.267, -0.247, -0.247, -0.253]
    deltas = [np.nan, np.nan, +0.467, -0.486, +0.021, +0.000, -0.006]
    ps     = [1.0,    0.02,   0.055,  0.02,   0.02,   0.02,   0.02]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))

    # Left: cumulative rho
    ax = axes[0]
    valid = [(n, r, p) for n, r, p in zip(names, rhos, ps)
             if not np.isnan(r)]
    ns_v, rs_v, ps_v = zip(*valid)
    bcols = [OI["green"]     if r > 0.1 else
             OI["vermillion"] if r < -0.05 else
             OI["gray"] for r in rs_v]
    bars = ax.barh(range(len(ns_v)), rs_v, color=bcols,
                   alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    for bar, r, p in zip(bars, rs_v, ps_v):
        sig = "$^*$" if p < 0.05 else ""
        ax.text(r + 0.006*np.sign(r),
                bar.get_y() + bar.get_height()/2,
                f"{r:+.3f}{sig}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(ns_v)))
    ax.set_yticklabels(ns_v, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Spearman $\\rho$ (test 2017–2019)")
    ax.set_title("(a) Cumulative Model", fontsize=9, fontweight="bold")

    # Right: marginal delta
    ax = axes[1]
    valid_d = [(n, d) for n, d in zip(names, deltas) if not np.isnan(d)]
    ns_d, ds_d = zip(*valid_d)
    dcols = [OI["green"] if d > 0.01 else
             OI["vermillion"] if d < -0.01 else
             OI["gray"] for d in ds_d]
    ax.barh(range(len(ns_d)), ds_d, color=dcols, alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    for i, d in enumerate(ds_d):
        if not np.isnan(d):
            ax.text(d + 0.005*np.sign(d) if d != 0 else 0.005,
                    i, f"{d:+.3f}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(ns_d)))
    ax.set_yticklabels(ns_d, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Marginal $\\Delta\\rho$ vs prior model")
    ax.set_title("(b) Feature Contributions", fontsize=9, fontweight="bold")

    fig.suptitle("Ablation Study: Stable Regime 2013–2019 "
                 "(Train 2013–2016, Test 2017–2019)",
                 fontsize=9, fontweight="bold", y=1.01)
    save_fig(fig, "fig6_ablation")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 7 — FOMC Vocabulary
# ══════════════════════════════════════════════════════════════════════════════

def fig7_fomc_vocab(docs: pd.DataFrame):
    log.info("  Fig 7: FOMC Vocabulary")
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from matplotlib.patches import Patch
    pub_style()

    fomc = docs[docs["event_type"]=="FOMC"].copy()
    tv   = TfidfVectorizer(max_features=300, stop_words="english",
                            ngram_range=(1,2), min_df=2)
    X    = tv.fit_transform(fomc["text"])
    sc   = StandardScaler(with_mean=False)
    m    = Ridge(alpha=0.5)
    m.fit(sc.fit_transform(X), fomc["avg_return_pct"].values)
    feats = np.array(tv.get_feature_names_out())
    coefs = m.coef_

    cat_colors = {
        "hawkish":    OI["orange"],
        "dovish":     OI["blue"],
        "strong":     OI["green"],
        "other":      OI["gray"],
    }

    def cat(w):
        w = w.lower()
        if any(k in w for k in ["elevat","remain","additional","vigilant","above"]):
            return "hawkish"
        if any(k in w for k in ["support","accommod","low","patient","holdings","treasury","measures"]):
            return "dovish"
        if any(k in w for k in ["increas","rose","strong","labor market","employment"]):
            return "strong"
        return "other"

    pos = [(feats[i], coefs[i]) for i in coefs.argsort()[-15:][::-1]]
    neg = [(feats[i], coefs[i]) for i in coefs.argsort()[:15]]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2))
    legend_els = [Patch(facecolor=v, label=k.capitalize())
                  for k, v in cat_colors.items()]

    for ax, wcs, panel_label, title in [
        (axes[0], pos, "(a)", "Predict positive returns\n(hawkish signals)"),
        (axes[1], neg, "(b)", "Predict negative returns\n(dovish signals)"),
    ]:
        words = [w for w, _ in wcs]
        cs    = [c for _, c in wcs]
        bcols = [cat_colors.get(cat(w), OI["gray"]) for w in words]
        ax.barh(range(len(words)), cs, color=bcols, alpha=0.85, edgecolor="white")
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=7.5)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.invert_yaxis()
        ax.set_xlabel("Ridge coefficient")
        ax.set_title(f"{panel_label} {title}", fontsize=9, fontweight="bold")
        ax.legend(handles=legend_els, fontsize=6.5, loc="lower right",
                  framealpha=0.8, edgecolor="none")

    fig.suptitle("FOMC Vocabulary: Hawkish vs. Dovish Linguistic Signals "
                 "in Banking Sector Returns",
                 fontsize=9, fontweight="bold", y=1.01)
    save_fig(fig, "fig7_fomc_vocab")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 8 — Vocabulary Regime Shift
# ══════════════════════════════════════════════════════════════════════════════

def fig8_vocab_shift(docs: pd.DataFrame):
    log.info("  Fig 8: Vocabulary Shift")
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    pub_style()

    periods = [("Pre-2020\n(2008–19)", 2008, 2019),
               ("Post-2020\n(2020–26)", 2020, 2026)]
    etypes  = ["CPI","NFP","FOMC"]
    p_cols  = [OI["gray"], OI["vermillion"]]
    N_SHOW  = 8

    fig, axes = plt.subplots(3, 2, figsize=(7.0, 6.5))

    for row, etype in enumerate(etypes):
        for col, (label, y1, y2) in enumerate(periods):
            ax  = axes[row, col]
            sub = docs[(docs["event_type"]==etype) &
                       (docs["year"]>=y1) & (docs["year"]<=y2)]
            if len(sub) < 10:
                ax.set_visible(False); continue

            tv = TfidfVectorizer(max_features=300, stop_words="english",
                                  ngram_range=(1,2), min_df=2)
            X  = tv.fit_transform(sub["text"])
            sc = StandardScaler(with_mean=False)
            m  = Ridge(alpha=1.0)
            m.fit(sc.fit_transform(X), sub["avg_return_pct"].values)
            feats = np.array(tv.get_feature_names_out())
            coefs = m.coef_

            all_w = ([(feats[i], coefs[i]) for i in coefs.argsort()[-N_SHOW//2:][::-1]] +
                     [(feats[i], coefs[i]) for i in coefs.argsort()[:N_SHOW//2]])
            all_w.sort(key=lambda x: x[1], reverse=True)
            words = [w for w, _ in all_w]
            cs    = [c for _, c in all_w]
            color = p_cols[col]
            bcols = [color if c > 0 else OI["gray"] for c in cs]

            ax.barh(range(len(words)), cs, color=bcols,
                    alpha=0.85, edgecolor="white")
            ax.set_yticks(range(len(words)))
            ax.set_yticklabels(words, fontsize=7)
            ax.axvline(0, color="black", linewidth=0.6)
            ax.invert_yaxis()

            clean = label.replace("\n", " ")
            ax.set_title(f"{etype} — {clean} ($n={len(sub)}$)",
                         fontsize=8, fontweight="bold")
            ax.set_xlabel("Ridge coef", fontsize=7.5)

    fig.suptitle("Vocabulary Shift Across the 2020 Structural Break\n"
                 "Grey = pre-2020, Vermillion = post-2020",
                 fontsize=9, fontweight="bold", y=1.01)
    save_fig(fig, "fig8_vocab_shift")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    import matplotlib.pyplot as plt
    log.info("=" * 60)
    log.info("Figure Finalization — Publication Quality")
    log.info("=" * 60)
    log.info("  Style: Okabe-Ito colors, 300dpi, 9pt fonts, serif")

    df, sent, docs, macro = load_data()

    pub_style()

    log.info("\nPaper 1 figures:")
    fig1_rolling_momentum(macro)
    fig2_tsne(df)           # needs finbert_embeddings.npz
    fig3_fomc_cosine(df)    # needs finbert_embeddings.npz
    fig4_cross_event(macro)
    fig5_granger(df)

    log.info("\nPaper 2 figures:")
    fig6_ablation()
    fig7_fomc_vocab(docs)
    fig8_vocab_shift(docs)

    log.info("\nDone. Output files:")
    for f in sorted(Path(".").glob("pub_fig*.png")):
        from PIL import Image
        img = Image.open(f)
        w, h = img.size
        dpi = img.info.get("dpi", (300,300))[0]
        log.info(f"  {f.name:<35} {w}x{h}px  {dpi}dpi  "
                 f"{w/dpi:.1f}x{h/dpi:.1f}in")


if __name__ == "__main__":
    main()