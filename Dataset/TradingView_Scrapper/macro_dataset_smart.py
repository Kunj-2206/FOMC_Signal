"""
smart_text_extraction_v2.py
============================
Improved text extraction for CPI/NFP press releases.

Fixes from v1:
  1. Detects BOILERPLATE-ONLY documents where clean_bls_text() failed
     to strip methodology sections (2008-2009, 2015-2019 CPI formats)
  2. Tighter detail stopping - stops after first DETAIL paragraph
     instead of allowing 2 consecutive
  3. Reports quality issues for upstream scraper fixes

TWO-PHASE APPROACH:
  Phase A: Text quality check
    - Does the text contain ANY economic claim?
      (X percent, rose, fell, increased, decreased)
    - If not -> flag as BOILERPLATE_ONLY, return empty string
    - This catches the ~18 docs where the scraper returned
      only methodology text

  Phase B: Structural extraction (same concept as v1)
    - Find the headline paragraph (first with aggregate economic claims)
    - Keep paragraphs with aggregate language
    - Stop at first paragraph with 2+ specific sub-index references
    - Hard cap: 6 paragraphs, 2500 chars

INPUT:  macro_dataset.csv (or macro_dataset_smart.csv to re-process)
OUTPUT: macro_dataset_smart_v2.csv
"""

import re
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ======================================================================
# PHASE A: TEXT QUALITY CHECK
# ======================================================================

def has_economic_content(text: str) -> bool:
    """
    Check if text contains ANY economic claims.
    Returns False for pure methodology/boilerplate text.

    Economic claims = sentences with:
      - A number + "percent"
      - A verb of change (rose, fell, increased, decreased, etc.)
      - Applied to an economic indicator (index, rate, employment, etc.)
    """
    if not text or len(text) < 100:
        return False

    text_lower = text.lower()

    # Must have at least one price/employment change claim
    change_patterns = [
        r'\d+\.?\d*\s*percent',
        r'(?:rose|fell|increased|decreased|declined|unchanged|gained)\s+(?:by\s+)?\d',
        r'(?:rose|fell|increased|decreased|declined)\s+\d+\.?\d*\s*percent',
        r'payroll employment (?:rose|increased|fell|decreased|changed)',
        r'unemployment rate (?:rose|fell|increased|decreased|changed|was)',
    ]

    matches = sum(1 for p in change_patterns if re.search(p, text_lower))

    # Need at least 2 economic claims to confirm it's not just a passing mention
    return matches >= 2


def is_methodology_text(text: str) -> bool:
    """Check if text is primarily methodology/boilerplate."""
    if not text:
        return True

    text_lower = text.lower()
    methodology_markers = [
        'sampling error',
        'standard error',
        'confidence interval',
        'index point change',
        'compound growth rate',
        'seasonally adjusted and unadjusted',
        'intervention analysis',
        'escalation agreements',
        'base period',
        'calculating index changes',
        'percent change standard errors',
        'variance estimates',
    ]

    marker_count = sum(1 for m in methodology_markers if m in text_lower)
    return marker_count >= 3


# ======================================================================
# PHASE B: STRUCTURAL EXTRACTION
# ======================================================================

def _count_aggregate(text: str) -> int:
    """Count aggregate-level economic references."""
    patterns = [
        r'\ball items\b',
        r'\bCPI-U\b',
        r'\bfood index\b',
        r'\benergy index\b',
        r'\bless food and energy\b',
        r'\b(?:over|for) the (?:last|past) (?:12|twelve) months?\b',
        r'\b12-month\b',
        r'\bnonfarm payroll\b',
        r'\bunemployment rate\b',
        r'\btotal (?:nonfarm )?employment\b',
    ]
    return sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))


def _count_specific(text: str) -> int:
    """
    Count DISTINCT specific sub-index references.
    Uses the BLS's consistent "index for X" / "X index" syntax.
    """
    p1 = re.findall(
        r'(?:the )?index(?:es)? for ([\w\s]{3,35}?)'
        r'(?:rose|fell|increased|decreased|declined|was unchanged|advanced)',
        text, re.IGNORECASE
    )
    p2 = re.findall(
        r'the ([\w\s]{3,25}?) index(?:es)?\s+'
        r'(?:rose|fell|increased|decreased|declined|was unchanged|advanced)',
        text, re.IGNORECASE
    )

    items = set()
    aggregate_terms = {'all items', 'food', 'energy', 'cpi', 'core',
                       'food at home', 'food away from home'}
    for match in p1 + p2:
        clean = match.strip().lower()
        if clean not in aggregate_terms and len(clean) > 3:
            items.add(clean)

    return len(items)


def _is_table_or_header(text: str) -> bool:
    """Check if text is a table residue or section header."""
    text_s = text.strip()
    if len(text_s) < 40:
        return True
    table_patterns = [
        r'^Table [A-Z]',
        r'^Seasonally adjusted',
        r'^Un-\s+adjusted',
        r'^Footnote',
        r'^\(\d+\)',
        r'^Not seasonally adjusted',
        r'^See footnote',
    ]
    return any(re.match(p, text_s, re.IGNORECASE) for p in table_patterns)


def extract_summary(text: str, event_type: str,
                    max_paragraphs: int = 6,
                    max_chars: int = 2500) -> str:
    """
    Extract macro summary from a CPI or NFP press release.

    Returns empty string if the text is pure boilerplate.
    """
    if event_type == "FOMC":
        return text

    if not text or len(text) < 100:
        return text or ""

    # Phase A: Quality check
    if is_methodology_text(text) and not has_economic_content(text):
        return ""

    # If text has economic content but starts with methodology,
    # find where the economics actually begins
    if is_methodology_text(text[:500]):
        # Search for the first economic claim
        match = re.search(
            r'(?:Consumer Price Index|CPI-U|nonfarm payroll|unemployment rate)'
            r'[^.]*(?:rose|fell|increased|decreased|percent)',
            text, re.IGNORECASE
        )
        if match:
            text = text[match.start():]
        elif has_economic_content(text):
            # Economics is somewhere - try to find it
            match = re.search(r'\d+\.?\d*\s+percent', text)
            if match:
                # Back up to start of sentence
                start = text.rfind('.', 0, match.start())
                if start > 0:
                    text = text[start + 1:].strip()

    # Phase B: Split and extract
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    if len(paragraphs) <= 2:
        paragraphs = [p.strip() for p in text.split('\n')
                      if p.strip() and len(p.strip()) > 40]

    if not paragraphs:
        return text[:max_chars] if has_economic_content(text) else ""

    # Find headline paragraph
    start_idx = 0
    for i, p in enumerate(paragraphs[:10]):
        if _is_table_or_header(p):
            continue
        if _count_aggregate(p) >= 2:
            start_idx = i
            break
        if has_economic_content(p):
            start_idx = i
            break

    # Collect summary paragraphs
    summary = []
    total_chars = 0

    for i in range(start_idx, len(paragraphs)):
        p = paragraphs[i]

        if len(summary) >= max_paragraphs:
            break
        if total_chars > max_chars and len(summary) >= 2:
            break
        if _is_table_or_header(p):
            continue

        agg = _count_aggregate(p)
        spec = _count_specific(p)

        # Stop at first detail-heavy paragraph (if we have enough summary)
        if spec >= 2 and len(summary) >= 2:
            break

        # Stop at high detail even if early
        if spec >= 3:
            break

        summary.append(p)
        total_chars += len(p)

    if not summary:
        # Last resort: return first chunk with economic content
        if has_economic_content(text):
            return text[:max_chars]
        return ""

    return '\n\n'.join(summary)


# ======================================================================
# DATASET PROCESSING
# ======================================================================

def process_dataset(input_path: str = "macro_dataset.csv",
                    output_path: str = "macro_dataset_smart_v2.csv"):
    """Apply smart extraction v2 to the full macro dataset."""
    log.info("=" * 60)
    log.info("SMART TEXT EXTRACTION v2")
    log.info("=" * 60)

    df = pd.read_csv(input_path)
    has_text = df['bls_text'].notna() & (df['bls_text'].str.len() > 100)
    log.info(f"  Loaded {input_path}: {len(df)} rows, {has_text.sum()} with text")

    # Apply extraction
    df['summary_text'] = df.apply(
        lambda row: extract_summary(row['bls_text'], row['event_type'])
        if pd.notna(row.get('bls_text')) and len(str(row.get('bls_text', ''))) > 100
        else '',
        axis=1
    )

    # Quality report
    has_summary = df['summary_text'].str.len() > 50
    empty_summary = has_text & ~has_summary

    log.info(f"\n  Results:")
    log.info(f"    With original text:  {has_text.sum()}")
    log.info(f"    With summary:        {has_summary.sum()}")
    log.info(f"    Empty (boilerplate): {empty_summary.sum()}")

    # Check for cross-document duplicates
    dup_check = df[has_summary].copy()
    dup_check['text_fingerprint'] = dup_check['summary_text'].str[:200]
    dup_groups = dup_check.groupby('text_fingerprint').filter(lambda x: len(x) > 1)
    n_cross_dup = len(dup_groups)
    log.info(f"    Cross-doc duplicates: {n_cross_dup}")

    if n_cross_dup > 0:
        log.info("    (These are documents where the scraper returned")
        log.info("     identical boilerplate - upstream fix needed)")
        dup_dates = dup_groups['date'].tolist()
        log.info(f"    Dates: {dup_dates[:10]}...")

    # Length stats
    if has_summary.sum() > 0:
        lengths = df.loc[has_summary, 'summary_text'].str.len()
        log.info(f"\n  Summary length stats:")
        log.info(f"    Mean:   {lengths.mean():.0f} chars")
        log.info(f"    Median: {lengths.median():.0f} chars")
        log.info(f"    Min:    {lengths.min():.0f} chars")
        log.info(f"    Max:    {lengths.max():.0f} chars")

        # Count by quality bucket
        good = (lengths >= 300) & (lengths <= 2500)
        short = lengths < 300
        long_ = lengths > 2500
        log.info(f"\n  Quality buckets:")
        log.info(f"    Good (300-2500 chars):  {good.sum()}")
        log.info(f"    Short (<300 chars):     {short.sum()}")
        log.info(f"    Long (>2500 chars):     {long_.sum()}")

    # Per event type
    for etype in ['CPI', 'NFP']:
        sub = df[df['event_type'] == etype]
        sub_text = sub[sub['bls_text'].str.len() > 100] if 'bls_text' in sub.columns else sub
        sub_summary = sub[sub['summary_text'].str.len() > 50]
        log.info(f"\n  {etype}: {len(sub_summary)}/{len(sub_text)} extracted")
        if len(sub_summary) > 0:
            slen = sub_summary['summary_text'].str.len()
            log.info(f"    Mean: {slen.mean():.0f} chars, "
                     f"Range: [{slen.min():.0f}, {slen.max():.0f}]")

    # Save
    df.to_csv(output_path, index=False)
    log.info(f"\n  Saved -> {output_path}")

    # List the boilerplate-only documents for upstream fix
    if empty_summary.sum() > 0:
        boilerplate_dates = df.loc[empty_summary, ['date', 'event_type']].values.tolist()
        log.info(f"\n  UPSTREAM FIX NEEDED: {len(boilerplate_dates)} dates where")
        log.info(f"  clean_bls_text() returned only methodology text:")
        for d, e in boilerplate_dates[:15]:
            log.info(f"    {d} {e}")
        if len(boilerplate_dates) > 15:
            log.info(f"    ... and {len(boilerplate_dates) - 15} more")

    return df


if __name__ == "__main__":
    process_dataset()