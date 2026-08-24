"""
training_dataset_fixes.py
==========================
Applies Fix 1 and Fix 3 to training_dataset.csv.

Fix 1 — Noise cleaning (NOT blind dropping):
  Three types of noise found, each handled differently:

  a) Pipe-table sentences (101 rows):  CLEAN
     Old BLS .htm files used ASCII pipes | for table formatting.
     The real sentence text is intact — the pipes are just separators.
     Strategy: remove pipe-bracketed blocks, rejoin the remaining text.
     Example:
       BEFORE: "See the note|\n |beginning on page 4..."
       AFTER:  "See the note beginning on page 4..."

  b) Pure table headers (13 rows):  DROP
     Lines like "Major indicators of labor market activity | Quarterly | averages"
     No real sentence content — nothing to salvage.

  c) URL sentences (24 rows):  DROP
     "These data are available on the CPI home page (http://www.bls.gov/cpi)..."
     Navigation boilerplate — no economic signal.

  d) Hyphenation artifacts (249 rows):  CLEAN (applies to ALL sentences)
     Old BLS PDF text has mid-word line breaks like "Sta-\ntistics"
     Fix: rejoin the hyphenated word across the line break.

Fix 3 — Add 2 missing confound dates:
  2008-12-16: FOMC cut rates to zero (ZLB) on the same day as CPI release.
              Return (+13%) was driven by FOMC, not CPI.
  2009-03-18: Fed announced $1.25T QE1 expansion on a CPI day.
              Return (+13%) was driven by QE, not CPI.
  These dates get confound_flag = True.

Run:
  python training_dataset_fixes.py

Input:  training_dataset.csv
Output: training_dataset_clean.csv
"""

import re
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

INPUT_FILE  = "training_dataset.csv"
OUTPUT_FILE = "training_dataset_clean.csv"

# ─── FIX 3: MISSING CONFOUND DATES ───────────────────────────────────────────
# Dates where a major Fed action coincided with a macro release,
# making the return label unreliable as a CPI/NFP signal.

ADDITIONAL_CONFOUND_DATES = {
    "2008-12-16",   # FOMC cut to ZLB (0-0.25%) same day as CPI — banks +13%
    "2009-03-18",   # Fed announced $1.25T QE1 expansion same day as CPI — banks +13%
}


# ─── FIX 1: CLEANING FUNCTIONS ───────────────────────────────────────────────

def fix_hyphenation(text: str) -> str:
    """
    Rejoins mid-word hyphens caused by PDF/text line-wrap formatting.
    Example: "Labor Sta-\ntistics" → "Labor Statistics"
    Only joins when the hyphen is at end of line AND next char is lowercase
    (to avoid joining legitimate compound words like "well-known").
    """
    return re.sub(r'(\w)-\n\s*([a-z])', r'\1\2', text)


def clean_pipe_noise(text: str) -> str:
    """
    Removes pipe-based ASCII table formatting from BLS .htm files.

    BLS used pipes as column separators in 2008-2009 era HTML releases:
      "See the note|\n |beginning on page 4..."
      → "See the note beginning on page 4..."

    Strategy: replace | + surrounding whitespace with a single space,
    then collapse multiple spaces.
    """
    # Remove pipe characters and the whitespace immediately around them
    cleaned = re.sub(r'\s*\|\s*', ' ', text)
    # Collapse multiple spaces and newlines
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    cleaned = re.sub(r'\n+', '\n', cleaned)
    return cleaned.strip()


def is_pure_table_header(text: str) -> bool:
    """
    Returns True if the sentence is a pure ASCII table header with no
    salvageable natural language content.
    Markers: contains "Quarterly averages", "Monthly data", "Category" in
    a pipe-formatted structure.
    """
    return bool(re.search(
        r'\|\s*(Quarterly|averages|Monthly\s+data|Category)\b',
        text, re.IGNORECASE
    ))


def is_url_boilerplate(text: str) -> bool:
    """
    Returns True if the sentence is primarily URL navigation boilerplate.
    These typically read: "These data are available at (http://...)"
    and carry no economic signal.
    """
    return bool(re.search(r'http[s]?://', text))


def clean_sentence(text: str) -> tuple[str, str]:
    """
    Applies all cleaning steps to a single sentence.

    Returns:
        (cleaned_text, action) where action is one of:
        'keep_clean'  — cleaned successfully, use the result
        'drop_table'  — pure table header, drop this row
        'drop_url'    — URL boilerplate, drop this row
    """
    # Check for pure drops first (nothing to save)
    if is_pure_table_header(text):
        return text, "drop_table"

    if is_url_boilerplate(text):
        return text, "drop_url"

    # Apply cleaning to everything else
    # Order matters: fix hyphens before pipe removal
    cleaned = fix_hyphenation(text)

    if '|' in cleaned:
        cleaned = clean_pipe_noise(cleaned)

    # Final whitespace normalisation
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    cleaned = cleaned.strip()

    # If cleaning reduced it below minimum useful length, drop it
    if len(cleaned) < 40:
        return cleaned, "drop_too_short"

    return cleaned, "keep_clean"


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    log.info("Loading training_dataset.csv...")
    df = pd.read_csv(INPUT_FILE)
    original_count = len(df)
    log.info(f"Loaded {original_count} rows")

    # ── Fix 3: flag additional confound dates ─────────────────────────────────
    log.info(f"\nFix 3: flagging {len(ADDITIONAL_CONFOUND_DATES)} additional confound dates...")
    newly_flagged = df['date'].isin(ADDITIONAL_CONFOUND_DATES) & ~df['confound_flag']
    df.loc[newly_flagged, 'confound_flag'] = True
    log.info(f"  Rows newly flagged as confound: {newly_flagged.sum()}")
    log.info(f"  Total confound rows now:        {df['confound_flag'].sum()}")

    # ── Fix 1: clean sentences ────────────────────────────────────────────────
    log.info("\nFix 1: cleaning sentences...")

    actions = {"keep_clean": 0, "drop_table": 0, "drop_url": 0,
               "drop_too_short": 0, "unchanged": 0}

    cleaned_texts = []
    row_actions   = []

    for _, row in df.iterrows():
        text = str(row["sentence"])

        # Quick check: if no noise markers, skip full processing
        has_noise = ('|' in text) or ('http' in text) or ('-\n' in text)
        if not has_noise:
            cleaned_texts.append(text)
            row_actions.append("unchanged")
            actions["unchanged"] += 1
            continue

        cleaned, action = clean_sentence(text)
        cleaned_texts.append(cleaned)
        row_actions.append(action)
        actions[action] += 1

    df["sentence"]     = cleaned_texts
    df["action"]       = row_actions
    df["sentence_len"] = df["sentence"].str.len()

    # Drop rows marked for removal
    drop_mask = df["action"].isin(["drop_table", "drop_url", "drop_too_short"])
    dropped_df = df[drop_mask].copy()
    df = df[~drop_mask].copy()
    df = df.drop(columns=["action"])

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\n=== RESULTS ===")
    log.info(f"Original rows:        {original_count}")
    log.info(f"Rows cleaned (kept):  {actions['keep_clean']}")
    log.info(f"Rows unchanged:       {actions['unchanged']}")
    log.info(f"Rows dropped (table): {actions['drop_table']}")
    log.info(f"Rows dropped (URL):   {actions['drop_url']}")
    log.info(f"Rows dropped (short): {actions['drop_too_short']}")
    log.info(f"Final row count:      {len(df)}")
    log.info(f"Rows removed:         {original_count - len(df)} "
             f"({(original_count - len(df))/original_count*100:.1f}%)")

    # Verify split distribution still intact
    log.info("\nSplit distribution after cleaning:")
    for split, count in df["split"].value_counts().items():
        log.info(f"  {split}: {count}")

    log.info("\nDirection distribution after cleaning:")
    for d, count in df["direction"].value_counts().items():
        log.info(f"  {d}: {count}")

    log.info("\nConfound flag distribution:")
    log.info(f"  confound=True:  {df['confound_flag'].sum()}")
    log.info(f"  confound=False: {(~df['confound_flag']).sum()}")

    # Spot-check a cleaned pipe sentence
    pipe_cleaned = df[df["sentence"].str.contains(r'\b\w+\b', regex=True) &
                      ~df["sentence"].str.contains(r'\|', regex=True)]
    log.info("\nSpot-check — cleaned pipe sentence sample:")
    sample_check = df[df["event_type"] == "NFP"].iloc[0]["sentence"]
    log.info(f"  {sample_check[:120]}")

    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    log.info(f"\nSaved → {OUTPUT_FILE}")

    # Save dropped rows separately for reference
    dropped_df.to_csv("training_dataset_dropped.csv", index=False)
    log.info(f"Dropped rows saved → training_dataset_dropped.csv")


if __name__ == "__main__":
    main()