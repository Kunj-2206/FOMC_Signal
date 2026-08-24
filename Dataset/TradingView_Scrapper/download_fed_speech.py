"""
download_fed_speeches.py
=========================
Run this LOCALLY. Scrapes all Fed Governor/President speeches from the
Federal Reserve website for 2018-2024.

REQUIRES: pip install requests beautifulsoup4 pandas

OUTPUT: fed_speeches_2018_2024.csv
  Columns: date, speaker, title, url, text, word_count

Then upload fed_speeches_2018_2024.csv to Claude for the
Sentiment Velocity analysis.

COVERAGE:
  ~800-1,000 speeches across all Fed officials, 2018-2024
  Takes ~20-30 minutes at polite crawl rate (0.4s/request)
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (academic research)"}
BASE    = "https://www.federalreserve.gov"

# Speech index URL pattern (one page per year)
def index_url(year):
    return f"{BASE}/newsevents/speech/{year}-speeches.htm"


def fetch_speech_index(year):
    """Scrape the speech index page for a given year."""
    url  = index_url(year)
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
    except Exception as e:
        print(f"  {year} index: connection error — {e}")
        return []

    if r.status_code != 200:
        # Try alternate URL formats
        for alt in [f"{BASE}/newsevents/speech/speeches{year}.htm",
                    f"{BASE}/newsevents/speech/{year}speech.htm"]:
            try:
                r2 = requests.get(alt, headers=HEADERS, timeout=10)
                if r2.status_code == 200:
                    r = r2
                    break
            except Exception:
                continue
        else:
            print(f"  {year} index: HTTP {r.status_code}")
            return []

    soup  = BeautifulSoup(r.text, "html.parser")
    links = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        # Speech links match pattern: /newsevents/speech/{speaker}{date}a.htm
        if re.search(r"/newsevents/speech/\w+\d{8}[a-z]?\.htm", href):
            full_url   = BASE + href if href.startswith("/") else href
            date_match = re.search(r"(\d{8})", href)
            if date_match:
                ds       = date_match.group(1)
                date_str = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
                # Extract speaker slug
                speaker_match = re.search(r"/speech/([a-z]+)\d{8}", href)
                speaker = speaker_match.group(1) if speaker_match else "unknown"
                title   = a.get_text(strip=True)[:200]
                links.append((date_str, speaker, title, full_url))

    print(f"  {year}: found {len(links)} speeches")
    return links


def fetch_speech_text(url):
    """Download and extract clean speech text."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
    except Exception as e:
        return ""

    if r.status_code != 200:
        return ""

    soup = BeautifulSoup(r.text, "html.parser")
    text = ""

    # Try content selectors in order
    for tag, attrs in [
        ("div", {"id": "article"}),
        ("div", {"class": "col-xs-12 col-sm-8 col-md-8"}),
        ("div", {"class": "container"}),
        ("div", {"id": "leftColumn"}),
    ]:
        node = soup.find(tag, attrs)
        if node:
            text = node.get_text(separator=" ", strip=True)
            break

    if not text:
        text = " ".join(p.get_text(separator=" ", strip=True)
                        for p in soup.find_all("p"))

    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    all_rows = []
    failed   = []

    for year in range(2018, 2025):
        print(f"\n=== {year} ===")
        links = fetch_speech_index(year)

        for date_str, speaker, title, url in links:
            text = fetch_speech_text(url)

            # Skip if too short (likely error page or transcript-only)
            if len(text) < 500:
                failed.append((date_str, url, "too short"))
                continue

            all_rows.append({
                "date":       date_str,
                "speaker":    speaker,
                "title":      title,
                "url":        url,
                "text":       text,
                "word_count": len(text.split()),
            })
            time.sleep(0.4)   # polite rate

        print(f"  Running total: {len(all_rows)} speeches collected")

    if not all_rows:
        print("\nERROR: No speeches collected.")
        print("Test this URL in your browser:")
        print("  https://www.federalreserve.gov/newsevents/speech/2024-speeches.htm")
        return

    df = pd.DataFrame(all_rows).sort_values("date").reset_index(drop=True)
    df.to_csv("fed_speeches_2018_2024.csv", index=False)

    print(f"\n{'='*55}")
    print(f"Saved: fed_speeches_2018_2024.csv")
    print(f"Total: {len(df)} speeches")
    print(f"Range: {df['date'].min()} → {df['date'].max()}")
    print(f"Failed/skipped: {len(failed)}")

    print("\nBy year:")
    df["year"] = df["date"].str[:4]
    for yr, g in df.groupby("year"):
        print(f"  {yr}: {len(g)} speeches  "
              f"avg {g['word_count'].mean():.0f} words  "
              f"speakers: {g['speaker'].nunique()}")

    print("\nTop speakers:")
    for spk, n in df["speaker"].value_counts().head(10).items():
        print(f"  {spk}: {n}")

    print("\nNext: upload fed_speeches_2018_2024.csv to Claude.")


if __name__ == "__main__":
    main()