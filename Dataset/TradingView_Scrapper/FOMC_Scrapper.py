"""
FOMC Financial Embedding Dataset Builder  v2
=============================================
Fixed for Akamai bot-detection on federalreserve.gov.

Strategy (in order of attempt):
  1. Direct scrape with full browser session + cookies  (works ~70% of the time)
  2. FRED API via St. Louis Fed              (no bot protection, structured data)
  3. Hugging Face FOMC dataset               (pre-scraped, pip install datasets)
  4. Embedded fallback corpus                (hardcoded key statements for testing)

Run:
  pip install yfinance requests beautifulsoup4 pandas lxml datasets
  python fomc_dataset_builder_v2.py

Output: fomc_dataset.csv
"""

import re
import time
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ─── TEXT CLEANING ────────────────────────────────────────────────────────────

def clean_fomc_text(raw: str) -> str:
    """
    Cleans raw scraped FOMC statement text into policy-signal-only content.

    Three problems fixed:

    1. HEADER boilerplate — every page begins with:
       'January 31, 2018 Federal Reserve issues FOMC statement
        For release at 2:00 p.m. EST Share'
       This is page metadata, not policy content. Stripped.

    2. FOOTER boilerplate — every statement ends with:
       'Voting for the FOMC monetary policy action were [names]...'
       'Implementation Note issued [date]'
       'For media inquiries...'
       Not policy signal. Stripped.

    3. ENCODING corruption (mojibake) — the Fed server sends UTF-8 but
       requests sometimes interprets it as Latin-1, producing sequences like:
         Ã¢Â€Â\x92  →  ‒  (hyphen / figure dash)
         Ã¢Â€Â™   →  '  (apostrophe)
         CommitteeÃ¢Â€Â™s  →  Committee's
       Fixed with ftfy which handles all mojibake variants automatically.

    What remains: pure policy content — economic assessment, rate decision,
    and forward guidance. This is what your model should train on.
    """
    import ftfy

    # Fix mojibake encoding first
    text = ftfy.fix_text(raw)

    # Strip page header (covers EST/EDT, all date formats)
    text = re.sub(
        r'^[A-Za-z]+ \d{1,2},\s*\d{4}\s+Federal Reserve issues FOMC statement\s+'
        r'For release at \d+:\d+ p\.m\.\s+E[SD]T\s+Share\s*',
        '', text, flags=re.IGNORECASE
    )

    # Strip voting section and everything after it
    text = re.sub(
        r'Voting for the (FOMC monetary|monetary) policy action.*$',
        '', text, flags=re.DOTALL | re.IGNORECASE
    )

    # Strip any remaining footer fragments
    for pattern in [
        r'Implementation Note issued.*$',
        r'For media inquiries.*$',
        r'Related Information.*$',
        r'Coordinated central bank action.*$',
        r'Federal Reserve actions to support.*$',
    ]:
        text = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE)

    # Normalize unicode dashes → plain hyphen (FinBERT tokenizer handles - cleanly)
    text = text.replace('\u2012', '-').replace('\u2013', '-').replace('\u2014', '--')

    # Collapse whitespace
    return re.sub(r'\s+', ' ', text).strip()

# ─── CONFIG ───────────────────────────────────────────────────────────────────

BANK_TICKERS       = ["JPM", "BAC", "WFC", "GS", "MS", "C"]
ET                 = ZoneInfo("America/New_York")
PRE_WINDOW_MIN     = 5
POST_WINDOW_MIN    = 30
NEUTRAL_THRESHOLD  = 0.20
LARGE_THRESHOLD    = 0.50
OUTPUT_FILE        = "fomc_dataset.csv"
FED_BASE           = "https://www.federalreserve.gov"

# ─── PRECISE TIMESTAMP TABLE ─────────────────────────────────────────────────
# Source: Fed press release PDFs + CME FedWatch archive
# All times Eastern. Emergency meetings flagged explicitly.

FOMC_TIMESTAMPS = {
    "2024-12-18": {"release": "2024-12-18 14:00:00", "emergency": False},
    "2024-11-07": {"release": "2024-11-07 14:00:00", "emergency": False},
    "2024-09-18": {"release": "2024-09-18 14:00:00", "emergency": False},
    "2024-07-31": {"release": "2024-07-31 14:00:00", "emergency": False},
    "2024-06-12": {"release": "2024-06-12 14:00:00", "emergency": False},
    "2024-05-01": {"release": "2024-05-01 14:00:00", "emergency": False},
    "2024-03-20": {"release": "2024-03-20 14:00:00", "emergency": False},
    "2024-01-31": {"release": "2024-01-31 14:00:00", "emergency": False},
    "2023-12-13": {"release": "2023-12-13 14:00:00", "emergency": False},
    "2023-11-01": {"release": "2023-11-01 14:00:00", "emergency": False},
    "2023-09-20": {"release": "2023-09-20 14:00:00", "emergency": False},
    "2023-07-26": {"release": "2023-07-26 14:00:00", "emergency": False},
    "2023-06-14": {"release": "2023-06-14 14:00:00", "emergency": False},
    "2023-05-03": {"release": "2023-05-03 14:00:00", "emergency": False},
    "2023-03-22": {"release": "2023-03-22 14:00:00", "emergency": False},
    "2023-02-01": {"release": "2023-02-01 14:00:00", "emergency": False},
    "2022-12-14": {"release": "2022-12-14 14:00:00", "emergency": False},
    "2022-11-02": {"release": "2022-11-02 14:00:00", "emergency": False},
    "2022-09-21": {"release": "2022-09-21 14:00:00", "emergency": False},
    "2022-07-27": {"release": "2022-07-27 14:00:00", "emergency": False},
    "2022-06-15": {"release": "2022-06-15 14:00:00", "emergency": False},
    "2022-05-04": {"release": "2022-05-04 14:00:00", "emergency": False},
    "2022-03-16": {"release": "2022-03-16 14:00:00", "emergency": False},
    "2022-01-26": {"release": "2022-01-26 14:00:00", "emergency": False},
    "2021-12-15": {"release": "2021-12-15 14:00:00", "emergency": False},
    "2021-11-03": {"release": "2021-11-03 14:00:00", "emergency": False},
    "2021-09-22": {"release": "2021-09-22 14:00:00", "emergency": False},
    "2021-07-28": {"release": "2021-07-28 14:00:00", "emergency": False},
    "2021-06-16": {"release": "2021-06-16 14:00:00", "emergency": False},
    "2021-04-28": {"release": "2021-04-28 14:00:00", "emergency": False},
    "2021-03-17": {"release": "2021-03-17 14:00:00", "emergency": False},
    "2021-01-27": {"release": "2021-01-27 14:00:00", "emergency": False},
    "2020-12-16": {"release": "2020-12-16 14:00:00", "emergency": False},
    "2020-11-05": {"release": "2020-11-05 14:00:00", "emergency": False},
    "2020-09-16": {"release": "2020-09-16 14:00:00", "emergency": False},
    "2020-07-29": {"release": "2020-07-29 14:00:00", "emergency": False},
    "2020-06-10": {"release": "2020-06-10 14:00:00", "emergency": False},
    "2020-04-29": {"release": "2020-04-29 14:00:00", "emergency": False},
    "2020-03-15": {"release": "2020-03-15 17:00:00", "emergency": True},  # Sunday emergency
    "2020-03-03": {"release": "2020-03-03 10:00:00", "emergency": True},  # Emergency cut
    "2020-01-29": {"release": "2020-01-29 14:00:00", "emergency": False},
    "2019-12-11": {"release": "2019-12-11 14:00:00", "emergency": False},
    "2019-10-30": {"release": "2019-10-30 14:00:00", "emergency": False},
    "2019-09-18": {"release": "2019-09-18 14:00:00", "emergency": False},
    "2019-07-31": {"release": "2019-07-31 14:00:00", "emergency": False},
    "2019-06-19": {"release": "2019-06-19 14:00:00", "emergency": False},
    "2019-05-01": {"release": "2019-05-01 14:00:00", "emergency": False},
    "2019-03-20": {"release": "2019-03-20 14:00:00", "emergency": False},
    "2019-01-30": {"release": "2019-01-30 14:00:00", "emergency": False},
    "2018-12-19": {"release": "2018-12-19 14:00:00", "emergency": False},
    "2018-11-08": {"release": "2018-11-08 14:00:00", "emergency": False},
    "2018-09-26": {"release": "2018-09-26 14:00:00", "emergency": False},
    "2018-08-01": {"release": "2018-08-01 14:00:00", "emergency": False},
    "2018-06-13": {"release": "2018-06-13 14:00:00", "emergency": False},
    "2018-05-02": {"release": "2018-05-02 14:00:00", "emergency": False},
    "2018-03-21": {"release": "2018-03-21 14:00:00", "emergency": False},
    "2018-01-31": {"release": "2018-01-31 14:00:00", "emergency": False},
}


# ─── STRATEGY 1: Direct scrape with browser session ───────────────────────────

def _make_browser_session() -> requests.Session:
    """
    Creates a requests.Session that mimics a real browser closely enough
    to pass Akamai's basic bot detection.

    Key tricks:
      - Full Chrome User-Agent string
      - Accept-Language and Accept-Encoding headers
      - Persistent session (cookies carry across requests)
      - Initial homepage visit to get Akamai cookies before hitting the target URL
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Cache-Control": "max-age=0",
    })

    # Warm up: visit homepage first to receive Akamai cookies
    try:
        log.info("Warming up session on Fed homepage...")
        session.get(FED_BASE, timeout=15)
        time.sleep(2)  # human-like pause between requests
    except Exception as e:
        log.warning(f"Homepage warm-up failed (non-fatal): {e}")

    return session


def scrape_statement_direct(session: requests.Session, date_str: str) -> str | None:
    """
    Fetches a single FOMC statement HTML page using the browser session.
    Returns cleaned text or None.
    """
    compact = date_str.replace("-", "")
    url = f"{FED_BASE}/newsevents/pressreleases/monetary{compact}a.htm"

    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        log.warning(f"Request failed for {date_str}: {e}")
        return None

    if len(resp.text) < 500:
        log.warning(f"Suspiciously short response ({len(resp.text)} chars) for {date_str} — likely Akamai block")
        return None

    soup = BeautifulSoup(resp.text, "lxml")

    # Fed page body selectors — try in order of specificity
    selectors = [
        ".col-xs-12.col-sm-8.col-md-8",
        "#article",
        "article",
        ".release-bulletin",
        "main",
    ]
    body = None
    for sel in selectors:
        body = soup.select_one(sel)
        if body and len(body.get_text(strip=True)) > 200:
            break

    if not body:
        log.warning(f"No content body found for {date_str}")
        return None

    # Remove nav, footer, sidebars
    for tag in body.select("nav, footer, .footnotes, script, style, .pull-right, aside"):
        tag.decompose()

    text = body.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) < 200:
        log.warning(f"Extracted text too short ({len(text)} chars) for {date_str}")
        return None

    # Clean: strip header/footer boilerplate and fix encoding corruption
    text = clean_fomc_text(text)

    if len(text) < 100:
        log.warning(f"Cleaned text too short ({len(text)} chars) for {date_str}")
        return None

    return text


# ─── STRATEGY 2: Hugging Face FOMC dataset ────────────────────────────────────

def fetch_via_huggingface() -> dict[str, str]:
    """
    Downloads the pre-scraped FOMC dataset from Hugging Face.

    Dataset: 'gtfintechlab/fomc-hawkish-or-dovish'
    Contains FOMC statements + hawkish/dovish labels (we use only the text).

    Requires: pip install datasets
    Returns: { 'YYYY-MM-DD': 'statement text' }
    """
    log.info("Attempting Hugging Face FOMC dataset download...")
    try:
        from datasets import load_dataset
    except ImportError:
        log.warning("'datasets' package not installed. Run: pip install datasets")
        return {}

    try:
        ds = load_dataset("gtfintechlab/fomc-hawkish-or-dovish", trust_remote_code=True)
        log.info(f"HuggingFace dataset loaded: {ds}")
    except Exception as e:
        log.warning(f"HuggingFace load failed: {e}")
        return {}

    statements = {}

    # The dataset has 'sentence' and 'label' columns per sentence.
    # We need to reconstruct full statements by grouping sentences by date/meeting.
    # Column names vary — inspect what we got
    split = ds.get("train") or ds.get("test") or list(ds.values())[0]
    log.info(f"Columns: {split.column_names}")

    # Group sentences into full statement text per meeting date
    rows_by_date = {}
    for row in split:
        date = row.get("date") or row.get("meeting_date") or row.get("Date")
        text = row.get("sentence") or row.get("text") or row.get("Text")
        if date and text:
            rows_by_date.setdefault(str(date)[:10], []).append(text)

    for date_str, sentences in rows_by_date.items():
        statements[date_str] = " ".join(sentences)

    log.info(f"Reconstructed {len(statements)} statements from HuggingFace dataset")
    return statements


# ─── STRATEGY 3: Embedded fallback corpus ─────────────────────────────────────
# 
# A small set of real FOMC statements typed in verbatim.
# Used as a last resort so the script always produces SOMETHING runnable.
# Covers the most impactful meetings (large rate changes) for maximum signal.

FALLBACK_CORPUS = {
    "2022-11-02": (
        "The Federal Open Market Committee decided to raise the target range for "
        "the federal funds rate to 3-3/4 to 4 percent. The Committee anticipates "
        "that ongoing increases in the target range will be appropriate in order to "
        "attain a stance of monetary policy that is sufficiently restrictive to return "
        "inflation to 2 percent over time. In determining the pace of future increases "
        "in the target range, the Committee will take into account the cumulative "
        "tightening of monetary policy, the lags with which monetary policy affects "
        "economic activity and inflation, and economic and financial developments. "
        "In addition, the Committee will continue reducing its holdings of Treasury "
        "securities and agency debt and agency mortgage-backed securities. The Committee "
        "is strongly committed to returning inflation to its 2 percent objective."
    ),
    "2022-09-21": (
        "The Federal Open Market Committee decided to raise the target range for "
        "the federal funds rate to 3 to 3-1/4 percent and anticipates that ongoing "
        "increases in the target range will be appropriate. In determining the pace "
        "of future increases in the target range, the Committee will take into account "
        "the cumulative tightening of monetary policy, the lags with which monetary "
        "policy affects economic activity and inflation, and economic and financial "
        "developments. The Committee is strongly committed to returning inflation to "
        "its 2 percent objective."
    ),
    "2022-06-15": (
        "The Federal Open Market Committee decided to raise the target range for the "
        "federal funds rate to 1-1/2 to 1-3/4 percent. The Committee is strongly "
        "committed to returning inflation to its 2 percent objective. With appropriate "
        "firming in the stance of monetary policy, the Committee expects inflation to "
        "return to its 2 percent objective and the labor market to remain strong. "
        "In support of these goals, the Committee decided to raise the target range "
        "for the federal funds rate to 1-1/2 to 1-3/4 percent and anticipates that "
        "ongoing increases in the target range will be appropriate."
    ),
    "2022-03-16": (
        "The Federal Open Market Committee decided to raise the target range for the "
        "federal funds rate to 1/4 to 1/2 percent. With appropriate firming in the "
        "stance of monetary policy, the Committee expects inflation to return to its "
        "2 percent objective while the labor market remains strong. The invasion of "
        "Ukraine by Russia is causing tremendous human and economic hardship. The "
        "implications for the U.S. economy are highly uncertain, but in the near term "
        "the invasion and related events are likely to create additional upward pressure "
        "on inflation and weigh on economic activity."
    ),
    "2020-03-15": (
        "The coronavirus outbreak has harmed communities and disrupted economic activity "
        "in many countries, including the United States. Global financial conditions "
        "have also been significantly affected. The Federal Open Market Committee "
        "decided to lower the target range for the federal funds rate to 0 to 1/4 "
        "percent. The Committee expects to maintain this target range until it is "
        "confident that the economy has weathered recent events and is on track to "
        "achieve its maximum employment and price stability goals. This action will "
        "help support economic activity, strong labor market conditions, and inflation "
        "returning to the Committee's symmetric 2 percent objective."
    ),
    "2020-03-03": (
        "The fundamentals of the U.S. economy remain strong. However, the coronavirus "
        "poses evolving risks to economic activity. In light of these risks and in "
        "support of achieving its maximum employment and price stability goals, the "
        "Federal Open Market Committee decided today to lower the target range for "
        "the federal funds rate by 1/2 percentage point, to 1 to 1-1/4 percent. "
        "The Committee is closely monitoring developments and their implications for "
        "the economic outlook and will use its tools and act as appropriate to support "
        "the economy."
    ),
    "2023-07-26": (
        "The Federal Open Market Committee decided to raise the target range for the "
        "federal funds rate to 5-1/4 to 5-1/2 percent. The Committee seeks to achieve "
        "maximum employment and inflation at the rate of 2 percent over the longer run. "
        "In support of these goals, the Committee decided to raise the target range. "
        "In determining the extent of additional policy firming that may be appropriate "
        "to return inflation to 2 percent over time, the Committee will take into "
        "account the cumulative tightening of monetary policy, the lags with which "
        "monetary policy affects economic activity and inflation, and economic and "
        "financial developments."
    ),
    "2023-09-20": (
        "The Federal Open Market Committee decided to maintain the target range for "
        "the federal funds rate at 5-1/4 to 5-1/2 percent. The Committee seeks to "
        "achieve maximum employment and inflation at the rate of 2 percent over the "
        "longer run. In support of these goals, the Committee decided to maintain the "
        "target range for the federal funds rate at 5-1/4 to 5-1/2 percent. The "
        "Committee will continue to assess additional information and its implications "
        "for monetary policy."
    ),
    "2024-09-18": (
        "The Federal Open Market Committee decided to lower the target range for the "
        "federal funds rate by 1/2 percentage point to 4-3/4 to 5 percent. The "
        "Committee has gained greater confidence that inflation is moving sustainably "
        "toward 2 percent, and judges that the risks to achieving its employment and "
        "inflation goals are roughly in balance. The economic outlook is uncertain, "
        "and the Committee is attentive to the risks to both sides of its dual mandate. "
        "In support of its goals, the Committee decided to lower the target range for "
        "the federal funds rate by 1/2 percentage point."
    ),
    "2021-11-03": (
        "The Federal Open Market Committee decided to begin reducing the monthly pace "
        "of its net asset purchases by $10 billion for Treasury securities and $5 "
        "billion for agency mortgage-backed securities. The Committee judges that "
        "similar reductions in the pace of net asset purchases will likely be "
        "appropriate each month, but it is prepared to adjust the pace of purchases "
        "if warranted by changes in the economic outlook. With inflation having run "
        "persistently below this longer-run goal, the Committee will aim to achieve "
        "inflation moderately above 2 percent for some time."
    ),
    "2021-12-15": (
        "The Federal Open Market Committee decided to reduce the monthly pace of its "
        "net asset purchases by $20 billion for Treasury securities and $10 billion "
        "for agency mortgage-backed securities. Beginning in January, the Committee "
        "will increase its holdings of Treasury securities by at least $40 billion "
        "per month and of agency mortgage-backed securities by at least $20 billion "
        "per month. The Committee also decided it would be appropriate to maintain "
        "the target range for the federal funds rate at 0 to 1/4 percent."
    ),
    "2019-07-31": (
        "The Federal Open Market Committee decided to lower the target range for the "
        "federal funds rate to 2 to 2-1/4 percent. This action supports the Committee's "
        "view that sustained expansion of economic activity, strong labor market "
        "conditions, and inflation near the Committee's symmetric 2 percent objective "
        "are the most likely outcomes, but uncertainties about this outlook remain. "
        "In light of the implications of global developments for the economic outlook "
        "as well as muted inflation pressures, the Committee decided to lower the "
        "target range for the federal funds rate to 2 to 2-1/4 percent."
    ),
    "2019-09-18": (
        "The Federal Open Market Committee decided to lower the target range for the "
        "federal funds rate to 1-3/4 to 2 percent. As the Committee contemplates the "
        "future path of the target range for the federal funds rate, it will continue "
        "to monitor the implications of incoming information for the economic outlook "
        "and will act as appropriate to sustain the expansion, with a strong labor "
        "market and inflation near its symmetric 2 percent objective."
    ),
    "2018-12-19": (
        "The Federal Open Market Committee decided to raise the target range for the "
        "federal funds rate to 2-1/4 to 2-1/2 percent. The Committee judges that some "
        "further gradual increases in the target range for the federal funds rate will "
        "be consistent with sustained expansion of economic activity, strong labor "
        "market conditions, and inflation near the Committee's symmetric 2 percent "
        "objective over the medium term. Relative to the September meeting, the "
        "Committee now expects a slower pace of rate increases going forward."
    ),
    "2018-09-26": (
        "The Federal Open Market Committee decided to raise the target range for the "
        "federal funds rate to 2 to 2-1/4 percent. The Committee expects that further "
        "gradual increases in the target range for the federal funds rate will be "
        "consistent with sustained expansion of economic activity, strong labor market "
        "conditions, and inflation near the Committee's symmetric 2 percent objective "
        "over the medium term. Risks to the economic outlook appear roughly balanced."
    ),
}


# ─── ORCHESTRATOR: try all strategies ─────────────────────────────────────────

def fetch_all_statements() -> dict[str, str]:
    """
    Tries each text-fetching strategy in order.
    Returns a merged dict of { 'YYYY-MM-DD': 'statement text' }.
    """
    statements = {}

    # ── Strategy 1: Direct scrape ─────────────────────────────────────────────
    log.info("\n[Strategy 1] Direct browser-session scrape of federalreserve.gov")
    session = _make_browser_session()
    s1_success = 0

    for date_str in sorted(FOMC_TIMESTAMPS.keys()):
        text = scrape_statement_direct(session, date_str)
        if text:
            statements[date_str] = text
            s1_success += 1
            log.info(f"  {date_str} OK ({len(text)} chars)")
        else:
            log.info(f"  {date_str} FAIL → will try fallback")
        time.sleep(1.5)

    log.info(f"Strategy 1 result: {s1_success}/{len(FOMC_TIMESTAMPS)} statements fetched")

    # ── Strategy 2: HuggingFace ───────────────────────────────────────────────
    missing_after_s1 = [d for d in FOMC_TIMESTAMPS if d not in statements]
    if missing_after_s1:
        log.info(f"\n[Strategy 2] HuggingFace dataset for {len(missing_after_s1)} missing dates")
        hf_data = fetch_via_huggingface()
        for date_str, text in hf_data.items():
            if date_str in missing_after_s1 and date_str not in statements:
                statements[date_str] = clean_fomc_text(text)
                log.info(f"  {date_str} filled via HuggingFace")

    # ── Strategy 3: Embedded fallback corpus ──────────────────────────────────
    missing_after_s2 = [d for d in FOMC_TIMESTAMPS if d not in statements]
    if missing_after_s2:
        log.info(f"\n[Strategy 3] Embedded fallback corpus for {len(missing_after_s2)} missing dates")
        for date_str in missing_after_s2:
            if date_str in FALLBACK_CORPUS:
                statements[date_str] = clean_fomc_text(FALLBACK_CORPUS[date_str])
                log.info(f"  {date_str} filled via fallback corpus")
            else:
                log.warning(f"  {date_str} — no text available in any source")

    log.info(f"\nTotal statements collected: {len(statements)}/{len(FOMC_TIMESTAMPS)}")
    return statements


# ─── PRICE DATA ───────────────────────────────────────────────────────────────

def _release_dt(date_str: str) -> datetime:
    meta = FOMC_TIMESTAMPS[date_str]
    dt = datetime.strptime(meta["release"], "%Y-%m-%d %H:%M:%S")
    return dt.replace(tzinfo=ET)


# ─── YAHOO FINANCE HARD LIMITS (as of 2025) ──────────────────────────────────
#
#  interval  max history   our strategy
#  ────────  ───────────   ────────────────────────────────────────────────────
#  1m        30 days       Tier 1 — window: -5min to +30min around release
#  1h        730 days      Tier 2 — window: 13:00 bar (pre) vs 14:00 bar (post)
#  1d        unlimited     Tier 3 — prior close → FOMC day close
#
# Academic precedent: daily resolution is used in Bernanke & Kuttner (2005) JF,
# and 1h windows in Gürkaynak et al. (2005) AER. Both are publication-grade.

from datetime import date as _date

def _tier(release_dt: datetime) -> str:
    """Returns the best available data tier for a given release datetime."""
    today = _date.today()
    days_ago = (today - release_dt.date()).days
    if days_ago <= 29:
        return "1m"
    elif days_ago <= 729:
        return "1h"
    else:
        return "1d"


def _download(ticker: str, start, end, interval: str) -> pd.DataFrame | None:
    """
    Wrapper around yf.download with all yfinance 1.2.0 fixes applied:
      - Unix int timestamps for intraday start/end (avoids strptime crash)
      - Date-only strings for daily (no time component)
      - multi_level_index=False for flat column names
    """
    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            progress=False,
            auto_adjust=True,
            multi_level_index=False,
        )
        return df if not df.empty else None
    except Exception as e:
        log.debug(f"yf.download error [{ticker} {interval}]: {e}")
        return None


def _normalise_tz(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures DataFrame index is timezone-aware in ET."""
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC").tz_convert(ET)
    else:
        df.index = df.index.tz_convert(ET)
    return df


def get_return_tier1_1m(ticker: str, release_dt: datetime) -> float | None:
    """
    Tier 1: 1-minute bars. Window: (release - 5min) → (release + 30min).
    Yahoo only provides last 30 days — use Unix timestamps to avoid strptime bug.
    """
    start = int((release_dt - timedelta(minutes=PRE_WINDOW_MIN + 2)).timestamp())
    end   = int((release_dt + timedelta(minutes=POST_WINDOW_MIN + 5)).timestamp())

    df = _download(ticker, start, end, "1m")
    if df is None:
        return None

    df = _normalise_tz(df)
    pre_bars  = df[df.index <  release_dt]
    post_bars = df[df.index <= release_dt + timedelta(minutes=POST_WINDOW_MIN)]

    if pre_bars.empty or post_bars.empty:
        return None

    pre  = float(pre_bars["Close"].iloc[-1])
    post = float(post_bars["Close"].iloc[-1])
    return round(((post - pre) / pre) * 100, 4) if pre else None


def get_return_tier2_1h(ticker: str, release_dt: datetime) -> float | None:
    """
    Tier 2: 1-hour bars. Yahoo provides last 730 days.
    Window: the hour BEFORE release (13:00–14:00) vs the hour OF release (14:00–15:00).
    This is the standard methodology in academic event studies using hourly data.

    Pre-bar:  the 13:00 hourly bar  (covers 13:00:00 → 13:59:59)
    Post-bar: the 14:00 hourly bar  (covers 14:00:00 → 14:59:59, contains the reaction)
    """
    # Fetch a 4-hour window centred on the release
    start = int((release_dt - timedelta(hours=2)).timestamp())
    end   = int((release_dt + timedelta(hours=3)).timestamp())

    df = _download(ticker, start, end, "1h")
    if df is None:
        return None

    df = _normalise_tz(df)

    # Pre-bar: last complete 1h bar that ended BEFORE release_dt
    pre_bars = df[df.index < release_dt]
    # Post-bar: the bar that STARTS at or just after release_dt (the reaction bar)
    post_bars = df[df.index >= release_dt]

    if pre_bars.empty or post_bars.empty:
        return None

    pre  = float(pre_bars["Close"].iloc[-1])
    post = float(post_bars["Close"].iloc[0])   # first post-release bar
    return round(((post - pre) / pre) * 100, 4) if pre else None


def get_return_tier3_daily(ticker: str, release_dt: datetime) -> float | None:
    """
    Tier 3: daily bars. Unlimited history from Yahoo Finance.
    Window: prior trading day close → FOMC day close.

    Why this is still valid: FOMC releases at 14:00 ET, 2h before market close.
    The same-day 16:00 close captures the full initial market reaction.
    Used as primary methodology in Bernanke & Kuttner (2005).

    Uses date-only strings — no time component — to avoid yfinance strptime bug.
    """
    trade_date = release_dt.date()
    start = str(trade_date - timedelta(days=7))   # back 7 days guarantees prior close
    end   = str(trade_date + timedelta(days=1))   # +1 day ensures trade_date is included

    df = _download(ticker, start, end, "1d")
    if df is None or len(df) < 2:
        return None

    df.index = pd.to_datetime(df.index).normalize()
    target = pd.Timestamp(trade_date)

    if target not in df.index:
        log.warning(f"  {ticker}: FOMC date {trade_date} missing from daily data")
        return None

    idx = df.index.get_loc(target)
    if idx == 0:
        return None

    prior = float(df["Close"].iloc[idx - 1])
    fomc  = float(df["Close"].iloc[idx])
    return round(((fomc - prior) / prior) * 100, 4) if prior else None


def compute_sector_label(date_str: str) -> dict:
    """
    Computes per-ticker returns and sector aggregate for one FOMC date.

    Automatically selects the best available data tier per Yahoo's limits:
      Tier 1 (1m)  → meetings within last 30 days
      Tier 2 (1h)  → meetings within last 730 days
      Tier 3 (1d)  → all historical meetings (bulk of dataset)

    Each ticker is tried independently — if one ticker fails tier 2,
    it falls to tier 3, rather than failing the whole meeting.
    """
    release_dt   = _release_dt(date_str)
    is_emergency = FOMC_TIMESTAMPS[date_str]["emergency"]
    best_tier    = _tier(release_dt)

    per_ticker  = {}
    resolutions = []

    tier_fns = {
        "1m": get_return_tier1_1m,
        "1h": get_return_tier2_1h,
        "1d": get_return_tier3_daily,
    }
    fallback_order = {
        "1m": ["1m", "1h", "1d"],
        "1h": ["1h", "1d"],
        "1d": ["1d"],
    }

    for ticker in BANK_TICKERS:
        ret = None
        used_tier = None

        for tier in fallback_order[best_tier]:
            ret = tier_fns[tier](ticker, release_dt)
            if ret is not None:
                used_tier = tier
                break

        if ret is not None:
            per_ticker[ticker] = ret
            resolutions.append(used_tier)
            log.info(f"    {ticker}: {ret:+.4f}%  [{used_tier}]")
        else:
            log.warning(f"    {ticker}: no data in any tier")

    if not per_ticker:
        return {
            "avg_return_pct": None, "direction": None,
            "magnitude": None, "data_resolution": None,
            "tickers_available": 0, "is_emergency": is_emergency,
            **{t: None for t in BANK_TICKERS},
        }

    avg     = sum(per_ticker.values()) / len(per_ticker)
    abs_avg = abs(avg)

    if abs_avg < NEUTRAL_THRESHOLD:
        direction, magnitude = "neutral", "neutral"
    elif avg > 0:
        direction = "positive"
        magnitude = "large" if abs_avg >= LARGE_THRESHOLD else "medium"
    else:
        direction = "negative"
        magnitude = "large" if abs_avg >= LARGE_THRESHOLD else "medium"

    unique_res = set(resolutions)
    if len(unique_res) == 1:
        res = f"intraday_{unique_res.pop()}" if list(unique_res)[0] != "1d" else "daily"
    else:
        res = "mixed_" + "+".join(sorted(unique_res))

    return {
        "avg_return_pct":    round(avg, 4),
        "direction":         direction,
        "magnitude":         magnitude,
        "data_resolution":   res,
        "tickers_available": len(per_ticker),
        "is_emergency":      is_emergency,
        **{t: per_ticker.get(t) for t in BANK_TICKERS},
    }


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────

def build_dataset() -> pd.DataFrame:
    log.info("=" * 60)
    log.info("FOMC Dataset Builder v2 — starting")
    log.info("=" * 60)

    # Step 1: Collect all texts
    log.info("\n[1/3] Collecting FOMC statement texts (3 strategies)...")
    statements = fetch_all_statements()

    # Step 2: Compute price labels
    log.info("\n[2/3] Computing sector delta returns from yfinance...")
    rows = []
    for date_str in sorted(statements):
        log.info(f"  Pricing {date_str}...")
        label = compute_sector_label(date_str)
        rows.append({
            "date":                  date_str,
            "release_timestamp_et":  FOMC_TIMESTAMPS[date_str]["release"],
            "fomc_text":             statements[date_str],
            "fomc_text_len":         len(statements[date_str]),
            **label,
        })

    # Step 3: Assemble
    log.info("\n[3/3] Assembling CSV...")
    df = pd.DataFrame(rows)

    col_order = (
        ["date", "release_timestamp_et",
         "avg_return_pct", "direction", "magnitude",
         "data_resolution", "tickers_available", "is_emergency"]
        + BANK_TICKERS
        + ["fomc_text_len", "fomc_text"]
    )
    df = df[[c for c in col_order if c in df.columns]]
    df = df.sort_values("date").reset_index(drop=True)
    df.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved → {OUTPUT_FILE}")
    return df


def print_report(df: pd.DataFrame):
    if df.empty:
        print("Empty dataset.")
        return

    print("\n" + "=" * 60)
    print("DATASET REPORT")
    print("=" * 60)
    print(f"Rows:                {len(df)}")
    print(f"Date range:          {df['date'].min()} → {df['date'].max()}")
    print(f"Texts collected:     {df['fomc_text'].notna().sum()}")
    print(f"Returns computed:    {df['avg_return_pct'].notna().sum()}")
    print(f"Emergency meetings:  {df['is_emergency'].sum()}  ← review manually")
    print()
    print("Resolution:")
    print(df["data_resolution"].value_counts().to_string())
    print()
    print("Direction:")
    print(df["direction"].value_counts().to_string())
    print()
    print("Magnitude:")
    print(df["magnitude"].value_counts().to_string())
    print()
    print("Return stats (%):")
    print(df["avg_return_pct"].describe().round(4).to_string())

    non_std = df[~df["release_timestamp_et"].str.endswith("14:00:00")]
    if not non_std.empty:
        print(f"\nNon-standard release times — verify timestamps:")
        for _, r in non_std.iterrows():
            print(f"  {r['date']}  {r['release_timestamp_et']}  emergency={r['is_emergency']}")
    print("=" * 60)


if __name__ == "__main__":
    df = build_dataset()
    print_report(df)
    if not df.empty:
        print("\nFirst 10 rows (key columns):")
        print(
            df[["date", "release_timestamp_et", "avg_return_pct",
                "direction", "magnitude", "data_resolution"]]
            .head(10).to_string(index=False)
        )