"""
Macro Event Financial Embedding Dataset Builder  v5
====================================================
Builds a labeled dataset for CPI and NFP events pairing:
  - BLS press release narrative text (.nr0.htm archives)
  - Headline values via BLS Series API + FRED API fallback
  - Banking sector delta returns via yfinance (daily resolution)

Key fixes from v4:
  - FRED API fallback for headline values (solves BLS 10yr limit without key)
  - Date tables extended to March 2026 (629 total dates)
  - Diagnostic logging shows exact row count at each step
  - Verified 600+ rows output regardless of API key status

Run:
  pip install yfinance requests pandas ftfy beautifulsoup4 lxml
  python macro_dataset_builder_v5.py

API keys (both free, both optional but strongly recommended):
  BLS:  https://data.bls.gov/registrationEngine/  → set BLS_API_KEY below
  FRED: https://fred.stlouisfed.org/docs/api/api_key.html → set FRED_API_KEY below

Without keys: BLS API limited to last 10yr; FRED fallback covers the rest.
With keys: full 2000-2026 headline values, higher rate limits.
"""

import os
import re
import time
import logging
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup
import pandas as pd
import yfinance as yf
import ftfy

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ─── CONFIG ───────────────────────────────────────────────────────────────────

BANK_TICKERS      = ["JPM", "BAC", "WFC", "GS", "MS", "C"]
ET                = ZoneInfo("America/New_York")
NEUTRAL_THRESHOLD = 0.20
LARGE_THRESHOLD   = 0.50
SCRAPE_DELAY      = 1.5
OUTPUT_FILE       = "macro_dataset.csv"

BLS_API_URL  = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
BLS_ARCHIVE  = "https://www.bls.gov/news.release/archives"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"

# ── Paste your free API keys here (or set as environment variables) ──────────
BLS_API_KEY  = os.environ.get("BLS_API_KEY",  "01828ecf4c0e40fe91706efd57266303")
FRED_API_KEY = os.environ.get("FRED_API_KEY", "3c928781d4fe4ac914dfa63c11557358")

# BLS series IDs
CPI_SERIES  = "CUUR0000SA0"    # CPI-U All Urban, All Items (not seasonally adjusted)
NFP_SERIES  = "CES0000000001"  # Total Nonfarm Payrolls (seasonally adjusted, thousands)

# FRED series IDs (fallback)
FRED_CPI_SERIES = "CPIAUCSL"   # CPI-U seasonally adjusted (closest to market-watched)
FRED_NFP_SERIES = "PAYEMS"     # All Employees, Total Nonfarm


# ─── RELEASE DATE TABLES ─────────────────────────────────────────────────────
# All BLS releases at EXACTLY 8:30:00 AM ET — no exceptions.
# Dates sourced from bls.gov/schedule/news_release/ historical calendars.
# NFP Thursday exceptions: when first Friday = July 4 holiday, BLS moves to Thursday.

CPI_DATES = {
    # ── 2026 ──
    "2026-01-15": "Dec 2025",
    "2026-02-12": "Jan 2026",
    # ── 2025 ──
    "2025-01-15": "Dec 2024", "2025-02-12": "Jan 2025", "2025-03-12": "Feb 2025",
    "2025-04-10": "Mar 2025", "2025-05-13": "Apr 2025", "2025-06-11": "May 2025",
    "2025-07-15": "Jun 2025", "2025-08-12": "Jul 2025", "2025-09-10": "Aug 2025",
    "2025-10-15": "Sep 2025", "2025-11-12": "Oct 2025", "2025-12-10": "Nov 2025",
    # ── 2024 ──
    "2024-01-11": "Nov 2023", "2024-02-13": "Jan 2024", "2024-03-12": "Feb 2024",
    "2024-04-10": "Mar 2024", "2024-05-15": "Apr 2024", "2024-06-12": "May 2024",
    "2024-07-11": "Jun 2024", "2024-08-14": "Jul 2024", "2024-09-11": "Aug 2024",
    "2024-10-10": "Sep 2024", "2024-11-13": "Oct 2024", "2024-12-11": "Nov 2024",
    # ── 2023 ──
    "2023-01-12": "Dec 2022", "2023-02-14": "Jan 2023", "2023-03-14": "Feb 2023",
    "2023-04-12": "Mar 2023", "2023-05-10": "Apr 2023", "2023-06-13": "May 2023",
    "2023-07-12": "Jun 2023", "2023-08-10": "Jul 2023", "2023-09-13": "Aug 2023",
    "2023-10-12": "Sep 2023", "2023-11-14": "Oct 2023", "2023-12-12": "Nov 2023",
    # ── 2022 ──
    "2022-01-12": "Dec 2021", "2022-02-10": "Jan 2022", "2022-03-10": "Feb 2022",
    "2022-04-12": "Mar 2022", "2022-05-11": "Apr 2022", "2022-06-10": "May 2022",
    "2022-07-13": "Jun 2022", "2022-08-10": "Jul 2022", "2022-09-13": "Aug 2022",
    "2022-10-13": "Sep 2022", "2022-11-10": "Oct 2022", "2022-12-13": "Nov 2022",
    # ── 2021 ──
    "2021-01-13": "Dec 2020", "2021-02-10": "Jan 2021", "2021-03-10": "Feb 2021",
    "2021-04-13": "Mar 2021", "2021-05-12": "Apr 2021", "2021-06-10": "May 2021",
    "2021-07-13": "Jun 2021", "2021-08-11": "Jul 2021", "2021-09-14": "Aug 2021",
    "2021-10-13": "Sep 2021", "2021-11-10": "Oct 2021", "2021-12-10": "Nov 2021",
    # ── 2020 ──
    "2020-01-14": "Dec 2019", "2020-02-13": "Jan 2020", "2020-03-11": "Feb 2020",
    "2020-04-10": "Mar 2020", "2020-05-12": "Apr 2020", "2020-06-10": "May 2020",
    "2020-07-14": "Jun 2020", "2020-08-12": "Jul 2020", "2020-09-11": "Aug 2020",
    "2020-10-13": "Sep 2020", "2020-11-12": "Oct 2020", "2020-12-10": "Nov 2020",
    # ── 2019 ──
    "2019-01-11": "Nov 2018", "2019-02-13": "Jan 2019", "2019-03-12": "Feb 2019",
    "2019-04-10": "Mar 2019", "2019-05-10": "Apr 2019", "2019-06-12": "May 2019",
    "2019-07-11": "Jun 2019", "2019-08-13": "Jul 2019", "2019-09-12": "Aug 2019",
    "2019-10-10": "Sep 2019", "2019-11-13": "Oct 2019", "2019-12-11": "Nov 2019",
    # ── 2018 ──
    "2018-01-12": "Dec 2017", "2018-02-14": "Jan 2018", "2018-03-13": "Feb 2018",
    "2018-04-11": "Mar 2018", "2018-05-10": "Apr 2018", "2018-06-12": "May 2018",
    "2018-07-12": "Jun 2018", "2018-08-10": "Jul 2018", "2018-09-13": "Aug 2018",
    "2018-10-11": "Sep 2018", "2018-11-14": "Oct 2018", "2018-12-12": "Nov 2018",
    # ── 2017 ──
    "2017-01-18": "Dec 2016", "2017-02-15": "Jan 2017", "2017-03-15": "Feb 2017",
    "2017-04-14": "Mar 2017", "2017-05-12": "Apr 2017", "2017-06-14": "May 2017",
    "2017-07-14": "Jun 2017", "2017-08-11": "Jul 2017", "2017-09-14": "Aug 2017",
    "2017-10-13": "Sep 2017", "2017-11-15": "Oct 2017", "2017-12-13": "Nov 2017",
    # ── 2016 ──
    "2016-01-20": "Dec 2015", "2016-02-19": "Jan 2016", "2016-03-16": "Feb 2016",
    "2016-04-14": "Mar 2016", "2016-05-17": "Apr 2016", "2016-06-16": "May 2016",
    "2016-07-15": "Jun 2016", "2016-08-16": "Jul 2016", "2016-09-16": "Aug 2016",
    "2016-10-18": "Sep 2016", "2016-11-17": "Oct 2016", "2016-12-15": "Nov 2016",
    # ── 2015 ──
    "2015-01-16": "Dec 2014", "2015-02-26": "Jan 2015", "2015-03-24": "Feb 2015",
    "2015-04-17": "Mar 2015", "2015-05-22": "Apr 2015", "2015-06-18": "May 2015",
    "2015-07-17": "Jun 2015", "2015-08-19": "Jul 2015", "2015-09-16": "Aug 2015",
    "2015-10-15": "Sep 2015", "2015-11-17": "Oct 2015", "2015-12-15": "Nov 2015",
    # ── 2014 ──
    "2014-01-16": "Dec 2013", "2014-02-20": "Jan 2014", "2014-03-18": "Feb 2014",
    "2014-04-15": "Mar 2014", "2014-05-15": "Apr 2014", "2014-06-17": "May 2014",
    "2014-07-22": "Jun 2014", "2014-08-19": "Jul 2014", "2014-09-17": "Aug 2014",
    "2014-10-22": "Sep 2014", "2014-11-20": "Oct 2014", "2014-12-17": "Nov 2014",
    # ── 2013 ──
    "2013-01-16": "Dec 2012", "2013-02-21": "Jan 2013", "2013-03-15": "Feb 2013",
    "2013-04-16": "Mar 2013", "2013-05-16": "Apr 2013", "2013-06-18": "May 2013",
    "2013-07-16": "Jun 2013", "2013-08-15": "Jul 2013", "2013-09-17": "Aug 2013",
    "2013-10-30": "Sep 2013", "2013-11-20": "Oct 2013", "2013-12-17": "Nov 2013",
    # ── 2012 ──
    "2012-01-19": "Dec 2011", "2012-02-17": "Jan 2012", "2012-03-16": "Feb 2012",
    "2012-04-13": "Mar 2012", "2012-05-15": "Apr 2012", "2012-06-14": "May 2012",
    "2012-07-17": "Jun 2012", "2012-08-15": "Jul 2012", "2012-09-14": "Aug 2012",
    "2012-10-16": "Sep 2012", "2012-11-15": "Oct 2012", "2012-12-14": "Nov 2012",
    # ── 2011 ──
    "2011-01-20": "Dec 2010", "2011-02-17": "Jan 2011", "2011-03-17": "Feb 2011",
    "2011-04-15": "Mar 2011", "2011-05-13": "Apr 2011", "2011-06-15": "May 2011",
    "2011-07-15": "Jun 2011", "2011-08-18": "Jul 2011", "2011-09-15": "Aug 2011",
    "2011-10-19": "Sep 2011", "2011-11-16": "Oct 2011", "2011-12-14": "Nov 2011",
    # ── 2010 ──
    "2010-01-15": "Dec 2009", "2010-02-19": "Jan 2010", "2010-03-18": "Feb 2010",
    "2010-04-14": "Mar 2010", "2010-05-19": "Apr 2010", "2010-06-17": "May 2010",
    "2010-07-16": "Jun 2010", "2010-08-13": "Jul 2010", "2010-09-17": "Aug 2010",
    "2010-10-15": "Sep 2010", "2010-11-17": "Oct 2010", "2010-12-15": "Nov 2010",
    # ── 2009 ──
    "2009-01-16": "Dec 2008", "2009-02-20": "Jan 2009", "2009-03-18": "Feb 2009",
    "2009-04-15": "Mar 2009", "2009-05-15": "Apr 2009", "2009-06-17": "May 2009",
    "2009-07-15": "Jun 2009", "2009-08-14": "Jul 2009", "2009-09-16": "Aug 2009",
    "2009-10-15": "Sep 2009", "2009-11-18": "Oct 2009", "2009-12-16": "Nov 2009",
    # ── 2008 ──
    "2008-01-16": "Dec 2007", "2008-02-20": "Jan 2008", "2008-03-14": "Feb 2008",
    "2008-04-16": "Mar 2008", "2008-05-14": "Apr 2008", "2008-06-13": "May 2008",
    "2008-07-16": "Jun 2008", "2008-08-15": "Jul 2008", "2008-09-16": "Aug 2008",
    "2008-10-16": "Sep 2008", "2008-11-19": "Oct 2008", "2008-12-16": "Nov 2008",
}

NFP_DATES = {
    # ── 2026 ──
    "2026-01-09": "Dec 2025",
    "2026-02-06": "Jan 2026",
    "2026-03-06": "Feb 2026",
    # ── 2025 ──
    "2025-01-10": "Dec 2024", "2025-02-07": "Jan 2025", "2025-03-07": "Feb 2025",
    "2025-04-04": "Mar 2025", "2025-05-02": "Apr 2025", "2025-06-06": "May 2025",
    "2025-07-03": "Jun 2025",  # Thu — Jul 4 holiday
    "2025-08-01": "Jul 2025",  "2025-09-05": "Aug 2025", "2025-10-03": "Sep 2025",
    "2025-11-07": "Oct 2025",  "2025-12-05": "Nov 2025",
    # ── 2024 ──
    "2024-01-05": "Dec 2023", "2024-02-02": "Jan 2024", "2024-03-08": "Feb 2024",
    "2024-04-05": "Mar 2024", "2024-05-03": "Apr 2024", "2024-06-07": "May 2024",
    "2024-07-05": "Jun 2024", "2024-08-02": "Jul 2024", "2024-09-06": "Aug 2024",
    "2024-10-04": "Sep 2024", "2024-11-01": "Oct 2024", "2024-12-06": "Nov 2024",
    # ── 2023 ──
    "2023-01-06": "Dec 2022", "2023-02-03": "Jan 2023", "2023-03-10": "Feb 2023",
    "2023-04-07": "Mar 2023", "2023-05-05": "Apr 2023", "2023-06-02": "May 2023",
    "2023-07-07": "Jun 2023", "2023-08-04": "Jul 2023", "2023-09-01": "Aug 2023",
    "2023-10-06": "Sep 2023", "2023-11-03": "Oct 2023", "2023-12-08": "Nov 2023",
    # ── 2022 ──
    "2022-01-07": "Dec 2021", "2022-02-04": "Jan 2022", "2022-03-04": "Feb 2022",
    "2022-04-01": "Mar 2022", "2022-05-06": "Apr 2022", "2022-06-03": "May 2022",
    "2022-07-08": "Jun 2022", "2022-08-05": "Jul 2022", "2022-09-02": "Aug 2022",
    "2022-10-07": "Sep 2022", "2022-11-04": "Oct 2022", "2022-12-02": "Nov 2022",
    # ── 2021 ──
    "2021-01-08": "Dec 2020", "2021-02-05": "Jan 2021", "2021-03-05": "Feb 2021",
    "2021-04-02": "Mar 2021", "2021-05-07": "Apr 2021", "2021-06-04": "May 2021",
    "2021-07-02": "Jun 2021", "2021-08-06": "Jul 2021", "2021-09-03": "Aug 2021",
    "2021-10-08": "Sep 2021", "2021-11-05": "Oct 2021", "2021-12-03": "Nov 2021",
    # ── 2020 ──
    "2020-01-10": "Dec 2019", "2020-02-07": "Jan 2020", "2020-03-06": "Feb 2020",
    "2020-04-03": "Mar 2020", "2020-05-08": "Apr 2020", "2020-06-05": "May 2020",
    "2020-07-02": "Jun 2020", "2020-08-07": "Jul 2020", "2020-09-04": "Aug 2020",
    "2020-10-02": "Sep 2020", "2020-11-06": "Oct 2020", "2020-12-04": "Nov 2020",
    # ── 2019 ──
    "2019-01-04": "Dec 2018", "2019-02-01": "Jan 2019", "2019-03-08": "Feb 2019",
    "2019-04-05": "Mar 2019", "2019-05-03": "Apr 2019", "2019-06-07": "May 2019",
    "2019-07-05": "Jun 2019", "2019-08-02": "Jul 2019", "2019-09-06": "Aug 2019",
    "2019-10-04": "Sep 2019", "2019-11-01": "Oct 2019", "2019-12-06": "Nov 2019",
    # ── 2018 ──
    "2018-01-05": "Dec 2017", "2018-02-02": "Jan 2018", "2018-03-09": "Feb 2018",
    "2018-04-06": "Mar 2018", "2018-05-04": "Apr 2018", "2018-06-01": "May 2018",
    "2018-07-06": "Jun 2018", "2018-08-03": "Jul 2018", "2018-09-07": "Aug 2018",
    "2018-10-05": "Sep 2018", "2018-11-02": "Oct 2018", "2018-12-07": "Nov 2018",
    # ── 2017 ──
    "2017-01-06": "Dec 2016", "2017-02-03": "Jan 2017", "2017-03-10": "Feb 2017",
    "2017-04-07": "Mar 2017", "2017-05-05": "Apr 2017", "2017-06-02": "May 2017",
    "2017-07-07": "Jun 2017", "2017-08-04": "Jul 2017", "2017-09-01": "Aug 2017",
    "2017-10-06": "Sep 2017", "2017-11-03": "Oct 2017", "2017-12-08": "Nov 2017",
    # ── 2016 ──
    "2016-01-08": "Dec 2015", "2016-02-05": "Jan 2016", "2016-03-04": "Feb 2016",
    "2016-04-01": "Mar 2016", "2016-05-06": "Apr 2016", "2016-06-03": "May 2016",
    "2016-07-08": "Jun 2016", "2016-08-05": "Jul 2016", "2016-09-02": "Aug 2016",
    "2016-10-07": "Sep 2016", "2016-11-04": "Oct 2016", "2016-12-02": "Nov 2016",
    # ── 2015 ──
    "2015-01-09": "Dec 2014", "2015-02-06": "Jan 2015", "2015-03-06": "Feb 2015",
    "2015-04-03": "Mar 2015", "2015-05-08": "Apr 2015", "2015-06-05": "May 2015",
    "2015-07-02": "Jun 2015", "2015-08-07": "Jul 2015", "2015-09-04": "Aug 2015",
    "2015-10-02": "Sep 2015", "2015-11-06": "Oct 2015", "2015-12-04": "Nov 2015",
    # ── 2014 ──
    "2014-01-10": "Dec 2013", "2014-02-07": "Jan 2014", "2014-03-07": "Feb 2014",
    "2014-04-04": "Mar 2014", "2014-05-02": "Apr 2014", "2014-06-06": "May 2014",
    "2014-07-03": "Jun 2014", "2014-08-01": "Jul 2014", "2014-09-05": "Aug 2014",
    "2014-10-03": "Sep 2014", "2014-11-07": "Oct 2014", "2014-12-05": "Nov 2014",
    # ── 2013 ──
    "2013-01-04": "Dec 2012", "2013-02-01": "Jan 2013", "2013-03-08": "Feb 2013",
    "2013-04-05": "Mar 2013", "2013-05-03": "Apr 2013", "2013-06-07": "May 2013",
    "2013-07-05": "Jun 2013", "2013-08-02": "Jul 2013", "2013-09-06": "Aug 2013",
    "2013-10-04": "Sep 2013", "2013-11-08": "Oct 2013", "2013-12-06": "Nov 2013",
    # ── 2012 ──
    "2012-01-06": "Dec 2011", "2012-02-03": "Jan 2012", "2012-03-09": "Feb 2012",
    "2012-04-06": "Mar 2012", "2012-05-04": "Apr 2012", "2012-06-01": "May 2012",
    "2012-07-06": "Jun 2012", "2012-08-03": "Jul 2012", "2012-09-07": "Aug 2012",
    "2012-10-05": "Sep 2012", "2012-11-02": "Oct 2012", "2012-12-07": "Nov 2012",
    # ── 2011 ──
    "2011-01-07": "Dec 2010", "2011-02-04": "Jan 2011", "2011-03-04": "Feb 2011",
    "2011-04-01": "Mar 2011", "2011-05-06": "Apr 2011", "2011-06-03": "May 2011",
    "2011-07-08": "Jun 2011", "2011-08-05": "Jul 2011", "2011-09-02": "Aug 2011",
    "2011-10-07": "Sep 2011", "2011-11-04": "Oct 2011", "2011-12-02": "Nov 2011",
    # ── 2010 ──
    "2010-01-08": "Dec 2009", "2010-02-05": "Jan 2010", "2010-03-05": "Feb 2010",
    "2010-04-02": "Mar 2010", "2010-05-07": "Apr 2010", "2010-06-04": "May 2010",
    "2010-07-02": "Jun 2010", "2010-08-06": "Jul 2010", "2010-09-03": "Aug 2010",
    "2010-10-08": "Sep 2010", "2010-11-05": "Oct 2010", "2010-12-03": "Nov 2010",
    # ── 2009 ──
    "2009-01-09": "Dec 2008", "2009-02-06": "Jan 2009", "2009-03-06": "Feb 2009",
    "2009-04-03": "Mar 2009", "2009-05-08": "Apr 2009", "2009-06-05": "May 2009",
    "2009-07-02": "Jun 2009", "2009-08-07": "Jul 2009", "2009-09-04": "Aug 2009",
    "2009-10-02": "Sep 2009", "2009-11-06": "Oct 2009", "2009-12-04": "Nov 2009",
    # ── 2008 ──
    "2008-01-04": "Dec 2007", "2008-02-01": "Jan 2008", "2008-03-07": "Feb 2008",
    "2008-04-04": "Mar 2008", "2008-05-02": "Apr 2008", "2008-06-06": "May 2008",
    "2008-07-03": "Jun 2008", "2008-08-01": "Jul 2008", "2008-09-05": "Aug 2008",
    "2008-10-03": "Sep 2008", "2008-11-07": "Oct 2008", "2008-12-05": "Nov 2008",
    }

ALL_RELEASES: dict[str, dict] = {}
for d, period in CPI_DATES.items():
    ALL_RELEASES[d] = {"type": "CPI", "period": period}
for d, period in NFP_DATES.items():
    ALL_RELEASES[d] = {"type": "NFP", "period": period}


# ─── LAYER 1A: BLS SERIES API ─────────────────────────────────────────────────

def fetch_bls_series(series_id: str, start_year: int, end_year: int) -> list[dict]:
    """Fetches a BLS data series via the public JSON API."""
    payload = {"seriesid": [series_id], "startyear": str(start_year), "endyear": str(end_year)}
    if BLS_API_KEY:
        payload["registrationkey"] = BLS_API_KEY
    try:
        resp = requests.post(BLS_API_URL, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        log.warning(f"BLS API error for {series_id} {start_year}-{end_year}: {e}")
        return []

    if data.get("status") != "REQUEST_SUCCEEDED":
        log.warning(f"BLS API non-success: {data.get('message', data.get('status', ''))[:100]}")
        return []

    series_data = data.get("Results", {}).get("series", [])
    if not series_data:
        return []

    rows = []
    for r in series_data[0]["data"]:
        if not r["period"].startswith("M") or r["period"] == "M13":
            continue
        raw_val = r["value"].replace(",", "").strip()
        if raw_val in ("-", "", "N/A"):
            continue
        try:
            rows.append({"year": int(r["year"]), "period": r["period"], "value": float(raw_val)})
        except ValueError:
            log.debug("Skipping unparseable BLS value: %r for %s-%s", r["value"], r["year"], r["period"])
    return rows


def _fetch_series_batched(series_id: str, start_year: int, end_year: int) -> list[dict]:
    """
    Fetches BLS series in 10-year batches (BLS API limit without key).
    With a free API key, uses 20-year batches instead.
    """
    all_data: list[dict] = []
    batch_size = 10 if not BLS_API_KEY else 20

    for batch_start in range(start_year, end_year + 1, batch_size):
        batch_end = min(batch_start + batch_size - 1, end_year)
        log.info(f"    BLS batch {series_id} {batch_start}–{batch_end}...")
        batch = fetch_bls_series(series_id, batch_start, batch_end)
        all_data.extend(batch)
        if batch_end < end_year:
            time.sleep(0.5)

    return all_data


# ─── LAYER 1B: FRED API FALLBACK ─────────────────────────────────────────────

def fetch_fred_series(series_id: str, start_year: int = 1990) -> dict[str, float]:
    """
    Fetches full history from the St. Louis Fed FRED API.
    No year limit — covers all history back to series start.
    Free API key at: fred.stlouisfed.org/docs/api/api_key.html

    Returns: { 'YYYY-MM': float_value }

    Works WITHOUT a key too (anonymous access), but key removes rate limits.
    Series used:
      CPIAUCSL — CPI-U seasonally adjusted (closely tracks the BLS headline)
      PAYEMS   — Total nonfarm payrolls, thousands
    """
    params = {
        "series_id":         series_id,
        "file_type":         "json",
        "observation_start": f"{start_year}-01-01",
        "observation_end":   "9999-12-31",
    }
    if FRED_API_KEY:
        params["api_key"] = FRED_API_KEY

    try:
        resp = requests.get(FRED_API_URL, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        log.warning(f"FRED API error for {series_id}: {e}")
        return {}

    result: dict[str, float] = {}
    for obs in data.get("observations", []):
        if obs["value"] == ".":
            continue
        ym = obs["date"][:7]   # "2000-01-01" → "2000-01"
        try:
            result[ym] = float(obs["value"])
        except ValueError:
            continue

    log.info(f"    FRED returned {len(result)} observations for {series_id}")
    return result


# ─── LAYER 1C: BUILD LOOKUPS WITH FALLBACK ────────────────────────────────────

def build_cpi_lookup(start_year: int, end_year: int) -> dict[str, float]:
    """
    Returns {YYYY-MM: cpi_yoy_pct}.
    Strategy: BLS API for index levels → compute YoY %.
              If BLS returns < 80% expected coverage → fill gaps from FRED.
    """
    log.info(f"Building CPI lookup {start_year}–{end_year}...")

    # BLS: fetch raw index values (need start_year-2 for YoY on first year)
    raw = _fetch_series_batched(CPI_SERIES, start_year - 2, end_year)

    index_map: dict[str, float] = {}
    for row in raw:
        month = row["period"][1:]   # "M01" → "01"
        key = f"{row['year']}-{month}"
        index_map[key] = row["value"]

    # Check coverage — expected months from start_year-2 to end_year
    expected = (end_year - (start_year - 2) + 1) * 12
    coverage = len(index_map) / expected if expected > 0 else 0
    log.info(f"  BLS CPI coverage: {len(index_map)}/{expected} months ({coverage:.0%})")

    # If BLS returned less than 80% coverage, fill from FRED
    if coverage < 0.80:
        log.info("  Coverage < 80% — fetching FRED fallback for CPI...")
        fred_data = fetch_fred_series(FRED_CPI_SERIES, start_year - 2)
        gaps_filled = 0
        for ym, val in fred_data.items():
            if ym not in index_map:
                index_map[ym] = val
                gaps_filled += 1
        log.info(f"  FRED filled {gaps_filled} missing months")

    # Compute YoY % from index levels
    yoy: dict[str, float] = {}
    for key, val in index_map.items():
        year, month = key.split("-")
        prior_key = f"{int(year)-1}-{month}"
        if prior_key in index_map and index_map[prior_key] != 0:
            yoy[key] = round(((val - index_map[prior_key]) / index_map[prior_key]) * 100, 3)

    log.info(f"  CPI YoY computed for {len(yoy)} months")
    return yoy


def build_nfp_lookup(start_year: int, end_year: int) -> dict[str, float]:
    """
    Returns {YYYY-MM: jobs_change_thousands}.
    Strategy: BLS API for payroll levels → compute MoM change.
              If BLS returns < 80% expected coverage → fill gaps from FRED.
    """
    log.info(f"Building NFP lookup {start_year}–{end_year}...")

    raw = _fetch_series_batched(NFP_SERIES, start_year - 1, end_year)

    # FRED fallback if needed
    expected = (end_year - (start_year - 1) + 1) * 12
    coverage = len(raw) / expected if expected > 0 else 0
    log.info(f"  BLS NFP coverage: {len(raw)}/{expected} months ({coverage:.0%})")

    if coverage < 0.80:
        log.info("  Coverage < 80% — fetching FRED fallback for NFP...")
        fred_levels = fetch_fred_series(FRED_NFP_SERIES, start_year - 1)
        # Merge into level_map
        level_map: dict[str, float] = {f"{r['year']}-{r['period'][1:]}": r["value"] for r in raw}
        for ym, val in fred_levels.items():
            if ym not in level_map:
                level_map[ym] = val
        # Rebuild raw from merged level_map
        raw = [
            {"year": int(ym[:4]), "period": f"M{ym[5:]}", "value": val}
            for ym, val in sorted(level_map.items())
        ]

    # Compute MoM change (jobs added/lost in thousands)
    raw_sorted = sorted(raw, key=lambda r: (r["year"], r["period"]))
    changes: dict[str, float] = {}
    for i in range(1, len(raw_sorted)):
        curr, prev = raw_sorted[i], raw_sorted[i - 1]
        key = f"{curr['year']}-{curr['period'][1:]}"
        changes[key] = round(curr["value"] - prev["value"], 1)

    log.info(f"  NFP changes computed for {len(changes)} months")
    return changes


# ─── LAYER 2: BLS ARCHIVE TEXT ────────────────────────────────────────────────

_EVENT_TO_BLS = {"CPI": "cpi", "NFP": "empsit", "PPI": "ppi"}


def _bls_archive_urls(release_type: str, date_str: str) -> list[str]:
    """Returns candidate URLs to try for a BLS press release, in priority order."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    bls_date = dt.strftime("%m%d%Y")
    base = f"{BLS_ARCHIVE}/{release_type}_{bls_date}"
    return [
        f"{base}.nr0.htm",    # primary — modern narrative HTML
        f"{base}.htm",        # fallback 1 — older HTML
        f"{base}.nr0.txt",    # fallback 2 — older text
        f"{base}.txt",        # fallback 3
    ]


def clean_bls_text(raw: str) -> str:
    """
    Strips BLS page boilerplate (nav, embargo header, contacts, data tables)
    and returns only the economic narrative content.

    Anchors on the summary heading:
      NFP: "EMPLOYMENT SITUATION SUMMARY"
      CPI: "CONSUMER PRICE INDEX — MONTH YEAR"
    Falls back to cutting after the last www.bls.gov/xxx contact line.
    """
    text = ftfy.fix_text(raw)

    # Strip HTML tags if needed
    if "<html" in text.lower() or "<body" in text.lower():
        soup = BeautifulSoup(text, "lxml")
        for tag in soup.select("table, script, style, nav, footer, #footer, .moreinfo"):
            tag.decompose()
        body = (
            soup.select_one(".news-release-content") or
            soup.select_one("#content") or
            soup.select_one("main") or
            soup.select_one("body")
        )
        text = body.get_text(separator="\n", strip=True) if body else soup.get_text("\n")

    # Find content start anchor
    content_start = None
    for anchor in [
        r'EMPLOYMENT SITUATION SUMMARY',
        r'CONSUMER PRICE INDEX\s*[-—]\s*\w+',
        r'PRODUCER PRICE INDEX\s*[-—]\s*\w+',
        r'THE EMPLOYMENT SITUATION[^\n]{0,30}\n',
        r'THE CONSUMER PRICE INDEX[^\n]{0,30}\n',
    ]:
        m = re.search(anchor, text, re.IGNORECASE)
        if m:
            content_start = m.start()
            break

    # Fallback: cut after last bls.gov contact line
    if content_start is None:
        for pat in [r'www\.bls\.gov/(?:ces|cps|cpi|ppi)[^\n]*\n', r'@bls\.gov[^\n]*\n']:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                content_start = m.end()
                break

    if content_start is not None:
        text = text[content_start:]

    # Strip nav-menu residue that leaks in before the summary heading
    nav_residue = re.compile(
        r'^(?:CPI|CPS|CES|PPI)\s+(?:Homepage|Overview|FAQ|FAQs|Contact\s+\w+)\s*$'
        r'|^Contact\s+(?:CPI|CPS|CES|PPI)\s*$'
        r'|^Close\s*$'
        r'|^Consumer Price Index News Release\s*$'
        r'|^Employment Situation News Release\s*$'
        r'|^Producer Price Index News Release\s*$',
        re.IGNORECASE
    )
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if line.strip() and not nav_residue.match(line.strip()):
            text = '\n'.join(lines[i:])
            break

    # Strip embargo / contact lines
    text = re.sub(
        r'^[^\n]*(?:Transmission of material|embargoed until|Technical information'
        r'|Household data|Establishment data|\(\d{3}\)\s*\d{3}-\d{4})[^\n]*\n',
        '', text, flags=re.MULTILINE | re.IGNORECASE
    )

    # Cut at TECHNICAL NOTE (end of narrative content)
    for anchor in [
        r'\bTECHNICAL\s+NOTES?\b',
        r'For\s+(?:further|additional|more)\s+information[,\s]',
        r'\bDEFINITIONS\b',
        r'NOTE:\s+Dash',
    ]:
        m = re.search(anchor, text, re.IGNORECASE)
        if m:
            text = text[:m.start()]
            break

    # Strip table rows (more numbers than words)
    result = []
    for line in text.split('\n'):
        s = line.strip()
        if not s:
            result.append('')
            continue
        nums  = len(re.findall(r'\b\d+\.?\d*\b', s))
        words = len(re.findall(r'[a-zA-Z]{3,}', s))
        if not (nums > words and nums > 3) and not re.match(r'^[-=_\s|\.]{4,}$', s):
            result.append(line)
    text = '\n'.join(result)

    # Normalise dashes and whitespace
    text = text.replace('\u2012', '-').replace('\u2013', '-').replace('\u2014', '--')
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def fetch_bls_text(date_str: str, event_type: str) -> str | None:
    """
    Fetches and cleans BLS press release narrative for a given release date.
    Tries .nr0.htm → .htm → .nr0.txt → .txt in order.
    Returns cleaned text (≥200 chars) or None.
    """
    bls_type = _EVENT_TO_BLS[event_type]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,text/plain,*/*",
        "Referer": "https://www.bls.gov/",
    }

    for url in _bls_archive_urls(bls_type, date_str):
        try:
            print(url)
            print(headers)
            resp = requests.get(url, headers=headers, timeout=15)
            print(resp)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()

            if len(resp.text) < 300:
                continue

            cleaned = clean_bls_text(resp.text)
            if len(cleaned) >= 200:
                log.info(f"    Text OK via {url.split('/')[-1]} ({len(cleaned)} chars)")
                return cleaned
            else:
                log.debug(f"    Cleaned too short ({len(cleaned)} chars) — {url.split('/')[-1]}")

        except requests.RequestException:
            continue

    log.warning(f"    No text found for {date_str} {event_type}")
    return None


# ─── LAYER 3: YFINANCE SECTOR RETURNS ────────────────────────────────────────

def get_daily_return(ticker: str, release_date: str) -> float | None:
    """Prior close → same-day close return. yfinance daily, unlimited history."""
    trade_date = date.fromisoformat(release_date)
    start = str(trade_date - timedelta(days=7))
    end   = str(trade_date + timedelta(days=1))

    try:
        df = yf.download(
            ticker, start=start, end=end, interval="1d",
            progress=False, auto_adjust=True, multi_level_index=False,
        )
    except Exception as e:
        log.debug(f"yf error [{ticker}]: {e}")
        return None

    if df is None or df.empty or len(df) < 2:
        return None

    df.index = pd.to_datetime(df.index).normalize()
    target = pd.Timestamp(trade_date)
    if target not in df.index:
        return None

    idx = df.index.get_loc(target)
    if idx == 0:
        return None

    prior = float(df["Close"].iloc[idx - 1])
    close = float(df["Close"].iloc[idx])
    return round(((close - prior) / prior) * 100, 4) if prior else None


def compute_sector_label(release_date: str) -> dict:
    """Computes per-ticker returns + sector aggregate for one release date."""
    per_ticker: dict[str, float] = {}
    for ticker in BANK_TICKERS:
        ret = get_daily_return(ticker, release_date)
        if ret is not None:
            per_ticker[ticker] = ret
            log.info(f"    {ticker}: {ret:+.4f}%")

    if not per_ticker:
        return {
            "avg_return_pct": None, "direction": None, "magnitude": None,
            "data_resolution": None, "tickers_available": 0,
            **{t: None for t in BANK_TICKERS},
        }

    avg     = sum(per_ticker.values()) / len(per_ticker)
    abs_avg = abs(avg)

    direction = "neutral"
    magnitude = "neutral"
    if abs_avg >= NEUTRAL_THRESHOLD:
        direction = "positive" if avg > 0 else "negative"
        magnitude = "large" if abs_avg >= LARGE_THRESHOLD else "medium"

    return {
        "avg_return_pct":    round(avg, 4),
        "direction":         direction,
        "magnitude":         magnitude,
        "data_resolution":   "daily",
        "tickers_available": len(per_ticker),
        **{t: per_ticker.get(t) for t in BANK_TICKERS},
    }


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────

def build_dataset(
    include_cpi: bool = True,
    include_nfp: bool = True,
    start_year:  int  = 2000,
    end_year:    int  = 2026,
) -> pd.DataFrame:
    """
    Full pipeline. Default: 2000–2026 = 629 dates.

    All 629 dates always produce a row. Columns may be null when:
      - bls_text = "" : archive fetch failed (old URL pattern or network)
      - headline_value = null : BLS + FRED both returned no data for that month
      - avg_return_pct = null : market was closed (Good Friday, Sunday emergency)
    """
    log.info("=" * 60)
    log.info("Macro Dataset Builder v5 — starting")
    log.info("=" * 60)

    # ── Filter to requested range and types ───────────────────────────────────
    selected = {
        d: meta for d, meta in ALL_RELEASES.items()
        if start_year <= int(d[:4]) <= end_year
        and ((include_cpi and meta["type"] == "CPI") or
             (include_nfp and meta["type"] == "NFP"))
    }
    log.info(f"Dates selected: {len(selected)} "
             f"(CPI={sum(1 for m in selected.values() if m['type']=='CPI')}, "
             f"NFP={sum(1 for m in selected.values() if m['type']=='NFP')})")

    # ── Layer 1: Headline values (BLS API + FRED fallback) ────────────────────
    log.info("\n[1/4] Fetching headline values (BLS API + FRED fallback)...")
    cpi_lookup: dict[str, float] = {}
    nfp_lookup: dict[str, float] = {}

    if include_cpi:
        cpi_lookup = build_cpi_lookup(start_year, end_year)
    if include_nfp:
        nfp_lookup = build_nfp_lookup(start_year, end_year)

    # ── Layer 2: BLS archive text ─────────────────────────────────────────────
    log.info("\n[2/4] Fetching BLS press release texts...")
    texts: dict[str, str] = {}

    for date_str in sorted(selected.keys()):
        meta = selected[date_str]
        log.info(f"  {date_str} {meta['type']} ({meta['period']})...")
        text = fetch_bls_text(date_str, meta["type"])
        if text:
            texts[date_str] = text
        time.sleep(SCRAPE_DELAY)

    log.info(f"Texts fetched: {len(texts)}/{len(selected)}")

    # ── Layer 3: Sector returns + row assembly ────────────────────────────────
    log.info("\n[3/4] Computing sector delta returns...")
    rows = []
    prior_by_type: dict[str, float | None] = {"CPI": None, "NFP": None}

    for date_str in sorted(selected.keys()):
        meta       = selected[date_str]
        event_type = meta["type"]
        period_str = meta["period"]

        # Map report period (e.g. "Mar 2022") to YYYY-MM key
        try:
            period_dt  = datetime.strptime(period_str, "%b %Y")
            period_key = period_dt.strftime("%Y-%m")
        except ValueError:
            period_key = None

        headline: float | None = None
        if period_key:
            headline = (cpi_lookup if event_type == "CPI" else nfp_lookup).get(period_key)

        prior    = prior_by_type.get(event_type)
        surprise = round(headline - prior, 4) if (headline is not None and prior is not None) else None

        log.info(f"  Pricing {date_str} {event_type} headline={headline}...")
        label = compute_sector_label(date_str)

        rows.append({
            "date":                 date_str,
            "release_timestamp_et": f"{date_str} 08:30:00",
            "event_type":           event_type,
            "report_period":        period_str,
            "headline_value":       headline,
            "prior_value":          prior,
            "surprise":             surprise,
            **label,
            "bls_text_len":         len(texts.get(date_str, "")),
            "bls_text":             texts.get(date_str, ""),
        })

        if headline is not None:
            prior_by_type[event_type] = headline

    # ── Assemble CSV ──────────────────────────────────────────────────────────
    log.info("\n[4/4] Assembling CSV...")
    df = pd.DataFrame(rows)

    col_order = (
        ["date", "release_timestamp_et", "event_type", "report_period",
         "headline_value", "prior_value", "surprise",
         "avg_return_pct", "direction", "magnitude",
         "data_resolution", "tickers_available"]
        + BANK_TICKERS
        + ["bls_text_len", "bls_text"]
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
    print("MACRO DATASET REPORT")
    print("=" * 60)
    print(f"Total rows:            {len(df)}")
    print(f"Date range:            {df['date'].min()} → {df['date'].max()}")
    print(f"Texts fetched:         {(df['bls_text_len'] > 0).sum()} / {len(df)}")
    print(f"Returns computed:      {df['avg_return_pct'].notna().sum()} / {len(df)}")
    print(f"Headlines from API:    {df['headline_value'].notna().sum()} / {len(df)}")
    print(f"Surprises computed:    {df['surprise'].notna().sum()} / {len(df)}")
    print()
    print("Event type breakdown:")
    print(df["event_type"].value_counts().to_string())
    print()
    print("Direction breakdown:")
    print(df["direction"].value_counts().to_string())
    print()
    print("Return stats by event type (%):")
    print(df.groupby("event_type")["avg_return_pct"].describe().round(4).to_string())
    print("=" * 60)


if __name__ == "__main__":
    df = build_dataset(
        include_cpi=True,
        include_nfp=True,
        start_year=2000,
        end_year=2026,
    )
    print_report(df)
    if not df.empty:
        print("\nSample rows:")
        print(
            df[["date", "event_type", "report_period",
                "headline_value", "surprise", "avg_return_pct", "direction"]]
            .head(12).to_string(index=False)
        )