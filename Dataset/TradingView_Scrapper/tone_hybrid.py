"""
tone_hybrid.py  (v2 — self-contained)
=======================================
Applies regime-aware numeric rules on top of LLM tone labels to fix
the 66% neutral imbalance problem.

Reads directly from:
  training_dataset.csv       — original sentences (has headline_value, surprise)
  documents_with_tone.csv    — LLM labels (from tone_labeler_free.py)

Writes:
  training_dataset_tone_hybrid.csv  ← USE THIS for finbert_finetune_v3.py

Why hybrid beats pure LLM:
  LLM sees only text, not economic regime.
  "CPI rose 0.2%" looks neutral in isolation — but in Oct 2022 (8% inflation
  era) it carries a completely different signal than in 2019 (below-target era).
  Numeric rules use headline_value + surprise + date to recover that context.

Strategy:
  FOMC:     always keep LLM label (hawkish/dovish/neutral)
  CPI/NFP:  if LLM said non-neutral → keep it
            if LLM said neutral → apply numeric rules
            if rules give a clear signal → override
            if rules inconclusive → keep neutral

Result: imbalance drops from 7.1× → ~3× (much more trainable).
"""

import sys
import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Input / output files ──────────────────────────────────────────────────────
SENTENCES_FILE = "training_dataset.csv"       # original — has headline_value + surprise
TONE_LABELS_FILE = "documents_with_tone.csv"  # from tone_labeler_free.py
OUTPUT_FILE = "training_dataset_tone_hybrid.csv"

UNIFIED_MAP = {
    "hawkish": "tightening",
    "hot":     "tightening",
    "dovish":  "easing",
    "cold":    "easing",
    "neutral": "neutral",
}


# ── Numeric rules ─────────────────────────────────────────────────────────────

def cpi_rule(yoy, surprise, year):
    """
    Regime-aware CPI classification from numbers alone.
    Returns 'hot', 'cold', or None (inconclusive).
    """
    # HOT: above-target inflation
    if not pd.isna(yoy):
        if year >= 2021 and yoy > 4.0:             return "hot"   # post-COVID surge
        if year < 2021  and yoy > 3.0:             return "hot"   # pre-COVID elevated
        if not pd.isna(surprise) and surprise > 0.3 and yoy > 2.0: return "hot"

    # COLD: below-target or deflationary
    if not pd.isna(yoy):
        if yoy < 0.5:                              return "cold"  # near deflation
        if year >= 2021 and yoy < 2.5:             return "cold"  # disinflation
        if year < 2021  and yoy < 1.0:             return "cold"  # below Fed target
        if not pd.isna(surprise) and surprise < -0.3 and yoy < 3.0: return "cold"

    # Surprise-only fallback (when headline missing)
    if pd.isna(yoy) and not pd.isna(surprise):
        if surprise > 0.4:   return "hot"
        if surprise < -0.4:  return "cold"

    return None


def nfp_rule(jobs, surprise):
    """
    NFP classification from numbers alone.
    Returns 'hot', 'cold', or None (inconclusive).
    """
    # HOT: strong hiring
    if not pd.isna(jobs):
        if jobs > 300:                                          return "hot"
        if jobs > 200 and not pd.isna(surprise) and surprise > 75:  return "hot"

    # COLD: weak hiring or job losses
    if not pd.isna(jobs):
        if jobs < 0:                                           return "cold"
        if jobs < 50:                                          return "cold"
        if jobs < 100 and not pd.isna(surprise) and surprise < -75: return "cold"

    # Surprise-only fallback
    if pd.isna(jobs) and not pd.isna(surprise):
        if surprise > 150:   return "hot"
        if surprise < -150:  return "cold"

    return None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("Hybrid Tone Labeler")
    log.info("=" * 60)

    # ── 1. Load files ─────────────────────────────────────────────────────────
    log.info(f"\nLoading {SENTENCES_FILE}...")
    try:
        df_sent = pd.read_csv(SENTENCES_FILE)
    except FileNotFoundError:
        log.error(f"Cannot find {SENTENCES_FILE} — run from the same folder as your data files")
        sys.exit(1)
    log.info(f"  {len(df_sent)} sentences, {df_sent['doc_id'].nunique()} documents")

    log.info(f"Loading {TONE_LABELS_FILE}...")
    try:
        df_tone = pd.read_csv(TONE_LABELS_FILE)
    except FileNotFoundError:
        log.error(f"Cannot find {TONE_LABELS_FILE} — run tone_labeler_free.py first")
        sys.exit(1)
    log.info(f"  {len(df_tone)} documents labeled")

    # Verify expected columns
    required_tone = {"doc_id", "tone", "tone_unified", "event_type"}
    missing = required_tone - set(df_tone.columns)
    if missing:
        log.error(f"documents_with_tone.csv is missing columns: {missing}")
        sys.exit(1)

    # ── 2. Build doc-level lookup with numeric signals ────────────────────────
    # Get headline_value and surprise from sentence file (first row per doc)
    log.info("\nBuilding doc-level numeric signal lookup...")
    doc_numerics = (
        df_sent
        .groupby("doc_id")
        .agg(
            headline_value = ("headline_value", "first"),
            surprise       = ("surprise",       "first"),
            date           = ("date",           "first"),
            event_type     = ("event_type",     "first"),
        )
        .reset_index()
    )

    # Merge LLM tone labels onto the numeric lookup
    df_docs = df_tone[["doc_id", "tone", "tone_unified"]].merge(
        doc_numerics, on="doc_id", how="inner"
    )
    log.info(f"  Matched {len(df_docs)} documents")

    # ── 3. Apply hybrid rules ─────────────────────────────────────────────────
    log.info("\nApplying hybrid rules...")

    n_kept     = 0
    n_override = 0
    n_neutral  = 0
    n_fomc     = 0

    for idx, row in df_docs.iterrows():
        etype = row["event_type"]
        llm   = str(row["tone"]).lower().strip()

        if etype == "FOMC":
            n_fomc += 1
            continue

        if llm != "neutral":
            n_kept += 1
            continue

        # LLM said neutral for macro — try numeric rules
        year = int(str(row["date"])[:4]) if not pd.isna(row["date"]) else 2015

        if etype == "CPI":
            rule = cpi_rule(row["headline_value"], row["surprise"], year)
        else:
            rule = nfp_rule(row["headline_value"], row["surprise"])

        if rule is not None:
            df_docs.at[idx, "tone"]         = rule
            df_docs.at[idx, "tone_unified"] = UNIFIED_MAP[rule]
            n_override += 1
        else:
            n_neutral += 1

    log.info(f"  FOMC (kept as-is):         {n_fomc}")
    log.info(f"  Non-neutral LLM (kept):    {n_kept}")
    log.info(f"  Neutral → overridden:      {n_override}")
    log.info(f"  Neutral → kept neutral:    {n_neutral}")

    # ── 4. Show distribution ──────────────────────────────────────────────────
    log.info("\nFinal label distribution:")
    counts = df_docs["tone_unified"].value_counts()
    total  = len(df_docs)
    for label, count in counts.items():
        log.info(f"  {label:<12}: {count:3d}  ({count/total*100:.1f}%)")

    max_ratio = counts.max() / counts.min() if counts.min() > 0 else float("inf")
    log.info(f"\n  Max imbalance ratio: {max_ratio:.1f}×  (was 7.1× before)")

    log.info("\nPer event type:")
    for etype in ["FOMC", "CPI", "NFP"]:
        sub = df_docs[df_docs["event_type"] == etype]
        log.info(f"  {etype}: {sub['tone'].value_counts().to_dict()}")

    # ── 5. Sanity check: tone vs return ───────────────────────────────────────
    # Merge avg_return_pct in for the check
    ret_lookup = df_sent.groupby("doc_id")["avg_return_pct"].first()
    df_docs["avg_return_pct"] = df_docs["doc_id"].map(ret_lookup)

    log.info("\nSanity check — mean return by tone:")
    for tone in ["tightening", "easing", "neutral"]:
        sub = df_docs[df_docs["tone_unified"] == tone]["avg_return_pct"].dropna()
        if len(sub) > 0:
            log.info(f"  {tone:<12}: mean={sub.mean():+.3f}%  n={len(sub)}")

    try:
        from scipy import stats as sp
        tight = df_docs[df_docs["tone_unified"]=="tightening"]["avg_return_pct"].dropna()
        ease  = df_docs[df_docs["tone_unified"]=="easing"]["avg_return_pct"].dropna()
        if len(tight) > 5 and len(ease) > 5:
            t, p = sp.ttest_ind(tight, ease)
            sig = "✓ significant (p<0.05)" if p < 0.05 else f"p={p:.3f}"
            log.info(f"\n  tightening vs easing t-test: {sig}")
    except ImportError:
        pass   # scipy optional

    # ── 6. Build final sentence-level training file ───────────────────────────
    log.info("\nBuilding final training file...")

    # Build a clean tone lookup from hybrid doc results
    tone_map    = df_docs.set_index("doc_id")["tone"]
    unified_map = df_docs.set_index("doc_id")["tone_unified"]

    df_out = df_sent.copy()
    df_out["tone"]         = df_out["doc_id"].map(tone_map)
    df_out["tone_unified"] = df_out["doc_id"].map(unified_map)

    # Drop sentences for any docs that failed labeling entirely
    before = len(df_out)
    df_out = df_out.dropna(subset=["tone", "tone_unified"])
    if before - len(df_out) > 0:
        log.warning(f"  Dropped {before-len(df_out)} sentences (unlabeled docs)")

    # Column order — put tone labels near front for clarity
    col_order = [
        "doc_id", "sentence_idx", "split",
        "sentence", "sentence_len",
        "date", "event_type", "report_period",
        "tone", "tone_unified",
        "direction", "avg_return_pct",
        "headline_value", "surprise",
        "is_emergency", "confound_flag", "data_resolution",
    ]
    df_out = df_out[[c for c in col_order if c in df_out.columns]]

    # ── 7. Save ───────────────────────────────────────────────────────────────
    df_out.to_csv(OUTPUT_FILE, index=False)
    log.info(f"\n✓ Saved → {OUTPUT_FILE}  ({len(df_out)} sentences)")

    # Verify file was actually written
    import os
    size_kb = os.path.getsize(OUTPUT_FILE) / 1024
    log.info(f"  File size: {size_kb:.0f} KB")

    log.info("\n" + "=" * 60)
    log.info("DONE — ready for FinBERT v3 training")
    log.info("=" * 60)
    log.info(f"  Input file:   {OUTPUT_FILE}")
    log.info(f"  Label column: tone_unified")
    log.info(f"  Labels:       tightening / easing / neutral")
    log.info("=" * 60)

    return df_out


if __name__ == "__main__":
    main()