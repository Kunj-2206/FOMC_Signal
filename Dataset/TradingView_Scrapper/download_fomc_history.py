"""
download_fomc_historical.py  (v2 - fixed URL format)
======================================================
Run this LOCALLY. The Feds INDEX pages changed URL structure pre-2018
but INDIVIDUAL statement pages work with the same direct URL pattern.

REQUIRES: pip install requests beautifulsoup4 pandas

OUTPUT: fomc_statements_2008_2017.csv  (columns: date, text, source_url)
Upload that CSV to Claude for the expanded 2008-2024 dataset analysis.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time

HEADERS = {"User-Agent": "Mozilla/5.0 (academic research)"}
BASE    = "https://www.federalreserve.gov/newsevents/pressreleases"

# All 80 scheduled FOMC meetings 2008-2017
FOMC_DATES = [
    "20080130","20080318","20080430","20080625","20080805","20080916","20081029","20081216",
    "20090128","20090318","20090429","20090624","20090812","20090923","20091104","20091216",
    "20100127","20100316","20100428","20100623","20100810","20100921","20101103","20100914",
    "20110126","20110315","20110427","20110622","20110809","20110921","20111102","20111213",
    "20120125","20120313","20120425","20120620","20120801","20120913","20121024","20121212",
    "20130130","20130320","20130501","20130619","20130731","20130918","20131030","20131218",
    "20140129","20140319","20140430","20140618","20140730","20140917","20141029","20141217",
    "20150128","20150318","20150429","20150617","20150729","20150917","20151028","20151216",
    "20160127","20160316","20160427","20160615","20160727","20160921","20161102","20161214",
    "20170201","20170315","20170503","20170614","20170726","20170920","20171101","20171213",
]


def date_to_iso(d):
    return d[:4] + "-" + d[4:6] + "-" + d[6:8]


def fetch(compact):
    date_str = date_to_iso(compact)
    for suffix in ["a", "b"]:
        url = BASE + "/monetary" + compact + suffix + ".htm"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
        except Exception:
            continue

        if r.status_code != 200:
            continue

        soup = BeautifulSoup(r.text, "html.parser")
        text = ""
        for tag, attrs in [("div", {"id": "article"}),
                            ("div", {"class": "col-xs-12 col-sm-8 col-md-8"}),
                            ("div", {"class": "container"})]:
            node = soup.find(tag, attrs)
            if node:
                text = node.get_text(separator=" ", strip=True)
                break
        if not text:
            text = " ".join(p.get_text(separator=" ", strip=True)
                            for p in soup.find_all("p"))
        text = re.sub(r"\s+", " ", text).strip()

        if len(text) < 300 or "federal" not in text.lower():
            continue

        print(f"  {date_str} ({suffix}): OK  {len(text):,} chars")
        return {"date": date_str, "text": text, "source_url": url}

    print(f"  {date_str}: FAILED (both suffixes returned no content)")
    return None


def main():
    rows = []
    for i, compact in enumerate(FOMC_DATES):
        if i == 0 or compact[:4] != FOMC_DATES[i-1][:4]:
            print("\n--- " + compact[:4] + " ---")
        result = fetch(compact)
        if result:
            rows.append(result)
        time.sleep(0.4)

    if not rows:
        print("\nERROR: No statements fetched.")
        print("Test this URL in your browser to confirm access:")
        print("  https://www.federalreserve.gov/newsevents/pressreleases/monetary20170213a.htm")
        return

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df.to_csv("fomc_statements_2008_2017.csv", index=False)

    date_min = df["date"].min()
    date_max = df["date"].max()
    print("\nSaved: fomc_statements_2008_2017.csv")
    print("Rows:  " + str(len(df)) + " of " + str(len(FOMC_DATES)) + " attempted")
    print("Range: " + date_min + " to " + date_max)
    print("\nBy year:")
    df["year"] = df["date"].str[:4]
    for yr, g in df.groupby("year"):
        print("  " + yr + ": " + str(len(g)) + " statements")
    print("\nNext: upload fomc_statements_2008_2017.csv to Claude.")


if __name__ == "__main__":
    main()