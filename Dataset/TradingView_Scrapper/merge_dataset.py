"""
Financial Embedding Dataset Merger
====================================
Combines fomc_dataset.csv + macro_dataset.csv into a unified training dataset.

Three output files:
  1. combined_dataset.csv        — full merged dataset (686 rows), document-level
  2. training_dataset.csv        — training-ready, sentence-split (~2,800-3,200 rows)
  3. training_dataset_stats.txt  — summary report

Run:
  pip install pandas nltk
  python merge_datasets.py

Inputs expected in same directory:
  fomc_dataset.csv   (57 rows,  from fomc_dataset_builder_v5.py)
  macro_dataset.csv  (629 rows, from macro_dataset_builder_v5.py)
"""

import re
import json
import logging
from pathlib import Path

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ─── CONFIG ───────────────────────────────────────────────────────────────────

FOMC_FILE    = "fomc_dataset.csv"
MACRO_FILE   = "macro_dataset.csv"
COMBINED_OUT = "combined_dataset.csv"
TRAINING_OUT = "training_dataset.csv"
STATS_OUT    = "training_dataset_stats.txt"

# Minimum sentence length to keep (shorter = noise)
MIN_SENTENCE_CHARS = 40

# Maximum sentences to extract per document, by event type.
# FOMC statements are already summary-only (~15 sentences) — no cap needed.
# NFP/CPI reports have 80-120 sentences but only the first ~15 are the
# market-relevant summary. The rest are sector-by-sector breakdowns that
# dilute the signal. Cap keeps only the high-signal summary section.
MAX_SENTENCES = {
    "FOMC": None,   # no cap — all sentences are signal
    "CPI":  15,     # keep summary section only
    "NFP":  15,     # keep summary section only
    "PPI":  15,
}

# Known confounding dates: FOMC + macro release same/adjacent day
# Returns on these dates are contaminated by two events simultaneously
# Flagged but NOT dropped — model can learn to down-weight them
CONFOUND_DATES = {
    "2019-12-11", "2020-06-10", "2024-06-12",   # same-day FOMC + CPI
    "2023-06-14", "2023-06-13",                   # FOMC day after CPI
    "2018-06-13", "2018-06-12",
    "2023-12-13", "2023-12-12",
    "2022-12-14", "2022-12-13",
    "2020-11-05", "2020-11-06",
}


# ─── STEP 1: LOAD AND NORMALISE ───────────────────────────────────────────────

def load_fomc(path: str) -> pd.DataFrame:
    """Loads FOMC dataset and normalises column names to shared schema."""
    df = pd.read_csv(path)
    log.info(f"FOMC loaded: {len(df)} rows")

    df = df.rename(columns={
        "fomc_text":     "text",
        "fomc_text_len": "text_len",
    })
    df["event_type"]      = "FOMC"
    df["report_period"]   = df["date"]
    df["headline_value"]  = None
    df["prior_value"]     = None
    df["surprise"]        = None
    df["text_available"]  = df["text"].str.len() > 100

    # is_emergency already present; add confound_flag
    df["confound_flag"] = df["date"].isin(CONFOUND_DATES)

    return df[[
        "date", "release_timestamp_et", "event_type", "report_period",
        "headline_value", "prior_value", "surprise",
        "avg_return_pct", "direction", "magnitude",
        "data_resolution", "tickers_available",
        "JPM", "BAC", "WFC", "GS", "MS", "C",
        "is_emergency", "confound_flag",
        "text_available", "text_len", "text",
    ]]


def load_macro(path: str) -> pd.DataFrame:
    """Loads macro dataset and normalises column names to shared schema."""
    df = pd.read_csv(path)
    log.info(f"Macro loaded: {len(df)} rows")

    df = df.rename(columns={
        "bls_text":     "text",
        "bls_text_len": "text_len",
    })
    df["is_emergency"] = False
    df["confound_flag"] = df["date"].isin(CONFOUND_DATES)

    # text_available may already exist (v5 script) or need computing
    if "text_available" not in df.columns:
        df["text_available"] = df["text_len"] > 200

    return df[[
        "date", "release_timestamp_et", "event_type", "report_period",
        "headline_value", "prior_value", "surprise",
        "avg_return_pct", "direction", "magnitude",
        "data_resolution", "tickers_available",
        "JPM", "BAC", "WFC", "GS", "MS", "C",
        "is_emergency", "confound_flag",
        "text_available", "text_len", "text",
    ]]


# ─── STEP 2: MERGE ────────────────────────────────────────────────────────────

def merge(fomc: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Concatenates both datasets, sorts by date, adds quality flags."""
    df = pd.concat([fomc, macro], ignore_index=True)
    df = df.sort_values("date").reset_index(drop=True)

    # usable_for_training: needs text + return label + not a holiday NaN
    df["usable_for_training"] = (
        df["text_available"] &
        df["avg_return_pct"].notna() &
        df["direction"].notna()
    )

    log.info(f"Combined: {len(df)} total rows")
    log.info(f"  Usable for training: {df['usable_for_training'].sum()}")
    log.info(f"  Confound flagged:    {df['confound_flag'].sum()}")
    log.info(f"  Emergency events:    {df['is_emergency'].sum()}")

    return df


# ─── STEP 3: SENTENCE SPLITTING ───────────────────────────────────────────────

def split_sentences(text: str, max_sentences: int | None = None) -> list[str]:
    """
    Splits a document into sentences suitable for FinBERT input.

    FinBERT max token limit is 512. Average FOMC/BLS sentence is ~25 tokens,
    so individual sentences comfortably fit without truncation.

    max_sentences: if set, stops after this many valid sentences.
      Use None for FOMC (all sentences are policy signal, ~15 total).
      Use 15 for NFP/CPI (first 15 = summary section; rest = sector tables).

    Uses regex rather than NLTK to handle financial abbreviations like
    "U.S.", "2 percent", "1-3/4" which confuse standard tokenizers.
    """
    text = text.replace("U.S.", "US").replace("p.m.", "pm").replace("a.m.", "am")
    text = re.sub(r'(\d+)-(\d+)', r'\1_\2', text)

    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

    cleaned = []
    for s in sentences:
        s = s.replace("US", "U.S.").replace(" pm", " p.m.").replace(" am", " a.m.")
        s = re.sub(r'(\d+)_(\d+)', r'\1-\2', s)
        s = s.strip()
        if len(s) >= MIN_SENTENCE_CHARS:
            cleaned.append(s)
        if max_sentences is not None and len(cleaned) >= max_sentences:
            break

    return cleaned


def build_sentence_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expands each document row into multiple sentence rows.
    Each sentence inherits the document's return label.

    Key design decision: sentences from the same document always go to the
    same train/test split (doc_id tracks this). Never split one document
    across train and test — that would be data leakage.

    Columns in output:
      doc_id          — original row index in combined_dataset.csv
      sentence_idx    — position of sentence within document (0-based)
      sentence        — the sentence text (FinBERT input)
      sentence_len    — character length
      + all label columns from source row
    """
    rows = []
    usable = df[df["usable_for_training"]].copy()
    log.info(f"Expanding {len(usable)} documents into sentences...")

    for doc_id, row in usable.iterrows():
        cap = MAX_SENTENCES.get(row["event_type"])
        sentences = split_sentences(str(row["text"]), max_sentences=cap)
        if not sentences:
            continue
        for i, sentence in enumerate(sentences):
            rows.append({
                "doc_id":          doc_id,
                "sentence_idx":    i,
                "sentence":        sentence,
                "sentence_len":    len(sentence),
                # Label columns
                "date":            row["date"],
                "event_type":      row["event_type"],
                "report_period":   row["report_period"],
                "avg_return_pct":  row["avg_return_pct"],
                "direction":       row["direction"],
                "magnitude":       row["magnitude"],
                "headline_value":  row["headline_value"],
                "surprise":        row["surprise"],
                "is_emergency":    row["is_emergency"],
                "confound_flag":   row["confound_flag"],
                "data_resolution": row["data_resolution"],
            })

    result = pd.DataFrame(rows)
    log.info(f"Sentence dataset: {len(result)} sentences from {len(usable)} documents")
    log.info(f"  Avg sentences/doc: {len(result)/len(usable):.1f}")
    return result


# ─── STEP 4: TRAIN / VALIDATION / TEST SPLIT ─────────────────────────────────

def make_splits(df_sentences: pd.DataFrame, df_combined: pd.DataFrame) -> pd.DataFrame:
    """
    Assigns each sentence a split (train/val/test) at the DOCUMENT level.
    All sentences from the same document get the same split — no leakage.

    Split strategy:
      test  (15%): most recent dates — simulates real-world deployment
      val   (15%): next most recent — used for hyperparameter tuning
      train (70%): everything else

    Temporal splitting (not random) is correct for financial time series.
    Random splitting would leak future information into training.
    """
    # Get unique doc_ids and their dates, sorted chronologically
    doc_dates = (
        df_combined.loc[df_sentences["doc_id"].unique(), "date"]
        .sort_values()
        .reset_index()
    )
    doc_dates.columns = ["doc_id", "date"]

    n = len(doc_dates)
    test_cutoff  = int(n * 0.85)
    val_cutoff   = int(n * 0.70)

    split_map = {}
    for i, row in doc_dates.iterrows():
        if i >= test_cutoff:
            split_map[row["doc_id"]] = "test"
        elif i >= val_cutoff:
            split_map[row["doc_id"]] = "val"
        else:
            split_map[row["doc_id"]] = "train"

    df_sentences["split"] = df_sentences["doc_id"].map(split_map)
    return df_sentences


# ─── STEP 5: STATS REPORT ────────────────────────────────────────────────────

def generate_report(df_combined: pd.DataFrame, df_training: pd.DataFrame) -> str:
    lines = []
    lines.append("=" * 65)
    lines.append("FINANCIAL EMBEDDING DATASET — MERGE REPORT")
    lines.append("=" * 65)
    lines.append("")

    lines.append("COMBINED DOCUMENT DATASET (combined_dataset.csv)")
    lines.append(f"  Total rows:          {len(df_combined)}")
    lines.append(f"  Date range:          {df_combined['date'].min()} → {df_combined['date'].max()}")
    lines.append(f"  Usable for training: {df_combined['usable_for_training'].sum()}")
    lines.append(f"  Confound flagged:    {df_combined['confound_flag'].sum()}")
    lines.append(f"  Emergency events:    {df_combined['is_emergency'].sum()}")
    lines.append("")
    lines.append("  Event type breakdown:")
    for etype, count in df_combined["event_type"].value_counts().items():
        lines.append(f"    {etype:<8} {count:4d} rows")
    lines.append("")
    lines.append("  Direction breakdown (usable rows only):")
    usable = df_combined[df_combined["usable_for_training"]]
    for d, c in usable["direction"].value_counts().items():
        pct = c / len(usable) * 100
        lines.append(f"    {d:<10} {c:4d}  ({pct:.1f}%)")
    lines.append("")

    lines.append("SENTENCE TRAINING DATASET (training_dataset.csv)")
    lines.append(f"  Total sentences:     {len(df_training)}")
    lines.append(f"  Source documents:    {df_training['doc_id'].nunique()}")
    lines.append(f"  Avg sentences/doc:   {len(df_training)/df_training['doc_id'].nunique():.1f}")
    lines.append("")
    lines.append("  Split breakdown:")
    for split in ["train", "val", "test"]:
        sub = df_training[df_training["split"] == split]
        n_docs = sub["doc_id"].nunique()
        lines.append(f"    {split:<6} {len(sub):5d} sentences  ({n_docs} documents)")
    lines.append("")
    lines.append("  Direction distribution per split:")
    lines.append(f"  {'Split':<8} {'positive':>10} {'negative':>10} {'neutral':>10}")
    lines.append(f"  {'-'*40}")
    for split in ["train", "val", "test"]:
        sub = df_training[df_training["split"] == split]
        counts = sub["direction"].value_counts()
        pos = counts.get("positive", 0)
        neg = counts.get("negative", 0)
        neu = counts.get("neutral", 0)
        lines.append(f"  {split:<8} {pos:>10} {neg:>10} {neu:>10}")
    lines.append("")

    lines.append("FINBERT TRAINING READINESS")
    n_train = len(df_training[df_training["split"] == "train"])
    if n_train >= 2000:
        status = "GOOD — above recommended minimum for fine-tuning"
    elif n_train >= 1000:
        status = "MARGINAL — trainable but expect variance; use early stopping"
    else:
        status = "LOW — consider adding more data (see README below)"
    lines.append(f"  Training sentences:  {n_train}  → {status}")
    lines.append("")

    lines.append("HOW TO USE THIS DATA FOR FINBERT")
    lines.append("")
    lines.append("  1. Primary task (direction classification, 3-class):")
    lines.append("     Input:  sentence (text)")
    lines.append("     Label:  direction (positive / negative / neutral)")
    lines.append("     Filter: training_dataset[training_dataset['split']=='train']")
    lines.append("")
    lines.append("  2. Regression task (return magnitude):")
    lines.append("     Input:  sentence (text)")
    lines.append("     Label:  avg_return_pct (float)")
    lines.append("     Note:   use doc-level return, all sentences get same value")
    lines.append("")
    lines.append("  3. Doc-level training (more conservative):")
    lines.append("     Use combined_dataset.csv directly, text column as input")
    lines.append("     Fewer examples but no sentence-correlation concern")
    lines.append("")
    lines.append("  IMPORTANT: always split by doc_id, not by sentence.")
    lines.append("  All sentences with the same doc_id must be in the same split.")
    lines.append("  The split column already handles this correctly.")
    lines.append("")
    lines.append("  For confound_flag=True rows: consider down-weighting during")
    lines.append("  training (loss_weight=0.5) since the return may reflect two")
    lines.append("  simultaneous events (e.g. FOMC day + CPI same day).")
    lines.append("")
    lines.append("=" * 65)

    return "\n".join(lines)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("Financial Embedding Dataset Merger")
    log.info("=" * 60)

    # Load
    log.info("\n[1/5] Loading datasets...")
    fomc  = load_fomc(FOMC_FILE)
    macro = load_macro(MACRO_FILE)

    # Merge
    log.info("\n[2/5] Merging...")
    combined = merge(fomc, macro)
    combined.to_csv(COMBINED_OUT, index=True, index_label="doc_id")
    log.info(f"Saved → {COMBINED_OUT}")

    # Sentence split
    log.info("\n[3/5] Splitting into sentences...")
    training = build_sentence_dataset(combined)

    # Train/val/test split
    log.info("\n[4/5] Assigning train/val/test splits (temporal)...")
    training = make_splits(training, combined)

    col_order = [
        "doc_id", "sentence_idx", "split",
        "sentence", "sentence_len",
        "date", "event_type", "report_period",
        "direction", "magnitude", "avg_return_pct",
        "headline_value", "surprise",
        "is_emergency", "confound_flag", "data_resolution",
    ]
    training = training[[c for c in col_order if c in training.columns]]
    training.to_csv(TRAINING_OUT, index=False)
    log.info(f"Saved → {TRAINING_OUT}")

    # Report
    log.info("\n[5/5] Generating report...")
    report = generate_report(combined, training)
    Path(STATS_OUT).write_text(report, encoding="utf-8")
    log.info(f"Saved → {STATS_OUT}")

    print("\n" + report)


if __name__ == "__main__":
    main()