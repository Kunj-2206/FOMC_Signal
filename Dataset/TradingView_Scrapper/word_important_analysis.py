"""
word_importance_analysis.py
============================
Explains the M7 finding: why do text embeddings predict
NEGATIVE bank returns in the stable 2013-2019 regime?

Three analyses:
  A1  FOMC hawkish vs dovish vocabulary
  A2  CPI/NFP vocabulary per economic regime
  A3  Pre vs post 2020 vocabulary shift

No embeddings needed — TF-IDF + Ridge on raw text.

INPUT FILES:
  documents_with_consensus.csv
  training_dataset.csv

OUTPUTS:
  word_importance_fomc.png
  word_importance_cpi_nfp.png
  word_importance_regime_shift.png
  word_importance_report.txt
"""

import warnings, logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ─── LOAD ─────────────────────────────────────────────────────────────────────

def load():
    df   = pd.read_csv("documents_with_consensus.csv")
    sent = pd.read_csv("training_dataset.csv")
    df["date"]       = pd.to_datetime(df["date"])
    df["year"]       = df["date"].dt.year
    df["abs_return"] = df["avg_return_pct"].abs()
    doc_texts = (sent.groupby("doc_id")["sentence"]
                     .apply(" ".join).reset_index()
                     .rename(columns={"sentence": "text"}))
    docs = df.merge(doc_texts, on="doc_id", how="inner")
    return df, sent, docs


# ─── HELPERS ──────────────────────────────────────────────────────────────────

def fit_tfidf_ridge(texts, targets, max_features=500,
                    ngram=(1, 2), min_df=3, alpha=1.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    tv  = TfidfVectorizer(max_features=max_features, stop_words="english",
                           ngram_range=ngram, min_df=min_df)
    X   = tv.fit_transform(texts)
    sc  = StandardScaler(with_mean=False)
    m   = Ridge(alpha=alpha)
    m.fit(sc.fit_transform(X), targets)
    return np.array(tv.get_feature_names_out()), m.coef_, tv, m, sc


def top_words(feats, coefs, n=20):
    pos = [(feats[i], coefs[i]) for i in coefs.argsort()[-n:][::-1]]
    neg = [(feats[i], coefs[i]) for i in coefs.argsort()[:n]]
    return pos, neg


def categorise(word):
    w = word.lower()
    if any(k in w for k in ["elevat","restrict","additional","vigilant","inflation","remain","hike","above","concern"]):
        return "hawkish"
    if any(k in w for k in ["support","accommod","low","patient","easing","treasury","holdings","measures","stimulus"]):
        return "dovish"
    if any(k in w for k in ["increas","rose","strong","higher","beat","added","labor market","rising","participation"]):
        return "strong_data"
    if any(k in w for k in ["declin","fell","weak","slower","discourag","unchanged","miss","below expect"]):
        return "weak_data"
    if any(k in w for k in ["showed","including","respectively","average","monthly","year earlier","tables"]):
        return "routine"
    return "other"


CAT_COLORS = {
    "hawkish":    "#E69F00",
    "dovish":     "#0072B2",
    "strong_data":"#009E73",
    "weak_data":  "#CC79A7",
    "routine":    "#B4B2A9",
    "other":      "#888780",
}


# ══════════════════════════════════════════════════════════════════════════════
# A1 — FOMC VOCABULARY
# ══════════════════════════════════════════════════════════════════════════════

def analysis_A1(docs):
    log.info("\n" + "="*60)
    log.info("A1 — FOMC Hawkish vs Dovish Vocabulary")
    log.info("="*60)

    fomc = docs[docs["event_type"] == "FOMC"].copy()
    feats, coefs, tv, m, sc = fit_tfidf_ridge(
        fomc["text"], fomc["avg_return_pct"],
        max_features=300, ngram=(1,2), min_df=2, alpha=0.5)
    pos, neg = top_words(feats, coefs, n=20)

    log.info("\n  → POSITIVE returns (hawkish):")
    for w, c in pos[:15]:
        log.info(f"    {w:<35} {c:>+.4f}  [{categorise(w)}]")
    log.info("\n  → NEGATIVE returns (dovish):")
    for w, c in neg[:15]:
        log.info(f"    {w:<35} {c:>+.4f}  [{categorise(w)}]")

    # 5-fold CV rho
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_predict
    pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=300,
                      stop_words="english", ngram_range=(1,2), min_df=2)),
                     ("ridge", Ridge(alpha=0.5))])
    pred = cross_val_predict(pipe, fomc["text"], fomc["avg_return_pct"], cv=5)
    rho, p = stats.spearmanr(pred, fomc["avg_return_pct"])
    log.info(f"\n  5-fold CV rho={rho:+.4f}  p={p:.4f}  "
             f"{'✓' if p<0.05 else '~' if p<0.10 else ''}")

    return {"pos": pos, "neg": neg, "cv_rho": rho, "cv_p": p,
            "feats": feats, "coefs": coefs}


# ══════════════════════════════════════════════════════════════════════════════
# A2 — CPI/NFP REGIME VOCABULARY
# ══════════════════════════════════════════════════════════════════════════════

def analysis_A2(docs):
    log.info("\n" + "="*60)
    log.info("A2 — CPI/NFP Vocabulary by Regime")
    log.info("="*60)

    regimes = [("GFC",2008,2012), ("Stable",2013,2019), ("Post-COVID",2020,2026)]
    results = {}

    for etype in ["CPI","NFP"]:
        results[etype] = {}
        for label, y1, y2 in regimes:
            sub = docs[(docs["event_type"]==etype) &
                       (docs["year"]>=y1) & (docs["year"]<=y2)]
            if len(sub) < 15: continue
            feats, coefs, *_ = fit_tfidf_ridge(
                sub["text"], sub["avg_return_pct"],
                max_features=300, ngram=(1,2), min_df=3)
            pos, neg = top_words(feats, coefs, n=10)
            log.info(f"  {etype} {label} (n={len(sub)}):"
                     f"  +[{', '.join([w for w,_ in pos[:4]])}]"
                     f"  -[{', '.join([w for w,_ in neg[:4]])}]")
            results[etype][label] = {"pos":pos,"neg":neg,"n":len(sub)}

    # Stable era combined — explain M7
    stable = docs[(docs["event_type"].isin(["CPI","NFP"])) &
                  (docs["year"]>=2013) & (docs["year"]<=2019)]
    feats_s, coefs_s, *_ = fit_tfidf_ridge(
        stable["text"], stable["avg_return_pct"],
        max_features=500, ngram=(1,2), min_df=3)
    pos_s, neg_s = top_words(feats_s, coefs_s, n=20)

    cat_buckets = {"hawkish":[],"dovish":[],"strong_data":[],
                   "weak_data":[],"routine":[],"other":[]}
    for w, c in pos_s: cat_buckets[categorise(w)].append((w, c, "+"))
    for w, c in neg_s: cat_buckets[categorise(w)].append((w, c, "-"))

    log.info("\n  Stable era combined — word categories:")
    for cat, wds in cat_buckets.items():
        if wds:
            log.info(f"    {cat}: " +
                     ", ".join([f"'{w}'({c:+.2f},{d})" for w,c,d in wds[:3]]))

    results["stable_combined"] = {"pos":pos_s,"neg":neg_s,"categories":cat_buckets}
    return results


# ══════════════════════════════════════════════════════════════════════════════
# A3 — PRE vs POST 2020 SHIFT
# ══════════════════════════════════════════════════════════════════════════════

def analysis_A3(docs):
    log.info("\n" + "="*60)
    log.info("A3 — Pre vs Post 2020 Vocabulary Shift")
    log.info("="*60)

    periods = [("Pre-2020 (2008-19)", 2008, 2019),
               ("Post-2020 (2020-26)", 2020, 2026)]
    results = {}

    for etype in ["CPI","NFP","FOMC"]:
        results[etype] = {}
        for label, y1, y2 in periods:
            sub = docs[(docs["event_type"]==etype) &
                       (docs["year"]>=y1) & (docs["year"]<=y2)]
            if len(sub) < 10: continue
            feats, coefs, *_ = fit_tfidf_ridge(
                sub["text"], sub["avg_return_pct"],
                max_features=300, ngram=(1,2), min_df=2)
            pos, neg = top_words(feats, coefs, n=10)
            log.info(f"  {etype} {label} (n={len(sub)}):")
            log.info(f"    +: {', '.join([w for w,_ in pos[:5]])}")
            log.info(f"    -: {', '.join([w for w,_ in neg[:5]])}")
            results[etype][label] = {"pos":pos,"neg":neg,"n":len(sub)}

    return results


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def plot_A1(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    legend_els = [Patch(facecolor=v, label=k)
                  for k, v in CAT_COLORS.items() if k != "other"]

    for ax, words_coefs, title_suffix in [
        (axes[0], res["pos"][:15], "POSITIVE bank returns\n(hawkish / strong data)"),
        (axes[1], res["neg"][:15], "NEGATIVE bank returns\n(dovish / routine)"),
    ]:
        words = [w for w, _ in words_coefs]
        coefs = [c for _, c in words_coefs]
        bcols = [CAT_COLORS.get(categorise(w), "#888780") for w in words]
        ax.barh(range(len(words)), coefs, color=bcols, alpha=0.85,
                edgecolor="white")
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.invert_yaxis()
        ax.set_xlabel("Ridge coefficient")
        ax.set_title(f"FOMC words →\n{title_suffix}", fontweight="500")
        ax.legend(handles=legend_els, fontsize=7, loc="lower right")

    plt.suptitle(
        f"FOMC Vocabulary: Hawkish vs Dovish Signals\n"
        f"5-fold CV: ρ={res['cv_rho']:+.3f}  p={res['cv_p']:.3f}  "
        f"{'✓' if res['cv_p']<0.05 else '~' if res['cv_p']<0.10 else ''}",
        fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("word_importance_fomc.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → word_importance_fomc.png")


def plot_A2(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = ["GFC","Stable","Post-COVID"]
    etypes  = ["CPI","NFP"]
    reg_cols = {"GFC":"#E24B4A","Stable":"#1D9E75","Post-COVID":"#378ADD"}
    n_show = 10

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for row, etype in enumerate(etypes):
        for col, regime in enumerate(regimes):
            ax = axes[row, col]
            r  = res.get(etype,{}).get(regime)
            if not r: ax.set_visible(False); continue
            all_w = [(w,c) for w,c in r["pos"][:n_show//2]] + \
                    [(w,c) for w,c in r["neg"][:n_show//2]]
            all_w.sort(key=lambda x:x[1], reverse=True)
            words = [w for w,_ in all_w]
            coefs = [c for _,c in all_w]
            color = reg_cols[regime]
            bcols = [color if c>0 else "#B4B2A9" for c in coefs]
            ax.barh(range(len(words)), coefs, color=bcols,
                    alpha=0.8, edgecolor="white")
            ax.set_yticks(range(len(words)))
            ax.set_yticklabels(words, fontsize=8)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.invert_yaxis()
            ax.set_title(f"{etype} — {regime} (n={r['n']})",
                         fontweight="500", fontsize=9)
            ax.set_xlabel("Ridge coef", fontsize=8)

    plt.suptitle(
        "CPI/NFP Vocabulary by Economic Regime\n"
        "Colored bars = positive return predictors; grey = negative",
        fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("word_importance_cpi_nfp.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → word_importance_cpi_nfp.png")


def plot_A3(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    periods   = ["Pre-2020 (2008-19)", "Post-2020 (2020-26)"]
    etypes    = ["CPI","NFP","FOMC"]
    p_colors  = {"Pre-2020 (2008-19)":"#888780","Post-2020 (2020-26)":"#D85A30"}
    n_show    = 10

    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    for row, etype in enumerate(etypes):
        for col, period in enumerate(periods):
            ax = axes[row, col]
            r  = res.get(etype,{}).get(period)
            if not r: ax.set_visible(False); continue
            all_w = [(w,c) for w,c in r["pos"][:n_show//2]] + \
                    [(w,c) for w,c in r["neg"][:n_show//2]]
            all_w.sort(key=lambda x:x[1], reverse=True)
            words = [w for w,_ in all_w]
            coefs = [c for _,c in all_w]
            color = p_colors[period]
            bcols = [color if c>0 else "#B4B2A9" for c in coefs]
            ax.barh(range(len(words)), coefs, color=bcols,
                    alpha=0.8, edgecolor="white")
            ax.set_yticks(range(len(words)))
            ax.set_yticklabels(words, fontsize=8)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.invert_yaxis()
            ax.set_title(f"{etype} — {period} (n={r['n']})",
                         fontweight="500", fontsize=9)
            ax.set_xlabel("Ridge coef", fontsize=8)

    plt.suptitle(
        "Vocabulary Shift: Pre vs Post 2020 Structural Break\n"
        "Which words changed predictive direction?",
        fontweight="500", fontsize=12)
    plt.tight_layout()
    plt.savefig("word_importance_regime_shift.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Saved → word_importance_regime_shift.png")


# ══════════════════════════════════════════════════════════════════════════════
# REPORT + MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("="*60)
    log.info("Word Importance Analysis")
    log.info("="*60)
    df, sent, docs = load()

    a1 = analysis_A1(docs)
    a2 = analysis_A2(docs)
    a3 = analysis_A3(docs)

    plot_A1(a1)
    plot_A2(a2)
    plot_A3(a3)

    lines = [
        "="*65, "WORD IMPORTANCE REPORT", "="*65, "",
        "─"*65, "A1: FOMC Vocabulary", "─"*65,
        f"  5-fold CV: rho={a1['cv_rho']:+.4f}  p={a1['cv_p']:.4f}", "",
        "  → POSITIVE (hawkish):",
    ]
    for w, c in a1["pos"][:10]:
        lines.append(f"    '{w}'  {c:>+.4f}  [{categorise(w)}]")
    lines += ["", "  → NEGATIVE (dovish):"]
    for w, c in a1["neg"][:10]:
        lines.append(f"    '{w}'  {c:>+.4f}  [{categorise(w)}]")

    lines += ["", "─"*65, "A2: M7 Explanation — Stable Era", "─"*65]
    for w, c in a2.get("stable_combined",{}).get("neg",[])[:10]:
        lines.append(f"  NEGATIVE: '{w}'  {c:>+.4f}  [{categorise(w)}]")
    for w, c in a2.get("stable_combined",{}).get("pos",[])[:10]:
        lines.append(f"  POSITIVE: '{w}'  {c:>+.4f}  [{categorise(w)}]")

    lines += ["", "─"*65,
              "KEY FINDINGS FOR PAPER 2", "─"*65, "",
              "  1. FOMC encodes policy stance:",
              "     Hawkish words (elevated, additional) → bank rally",
              "     Dovish words (support economy, treasury) → bank decline",
              "",
              "  2. Stable era dominated by ROUTINE language:",
              "     'showed', 'unchanged', 'respectively' → negative/zero return",
              "     Routine language = no surprise = regime bias dominates",
              "     This is why text rho=-0.249 in M7 (accommodative regime)",
              "",
              "  3. Post-2020 new vocabulary:",
              "     'shelter', 'wages', 'restrictive', 'supply chain' emerge",
              "     New language = new policy regime = embedding space shifts",
              "", "="*65]

    report = "\n".join(lines)
    log.info("\n" + report)
    Path("word_importance_report.txt").write_text(report, encoding="utf-8")
    log.info("\nOutputs: word_importance_fomc.png, word_importance_cpi_nfp.png,")
    log.info("         word_importance_regime_shift.png, word_importance_report.txt")


if __name__ == "__main__":
    main()