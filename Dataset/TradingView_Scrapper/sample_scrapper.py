"""
bls_diagnostic_v2.py
=====================
Fixed diagnostic for BLS archive access.

BLS recently tightened bot detection. The fix:
  1. Use a requests.Session() (maintains cookies like a real browser)
  2. Updated User-Agent to current Chrome version
  3. Add all standard browser headers
  4. First visit the main page to get cookies, THEN fetch archives

USAGE:
  python bls_diagnostic_v2.py
"""

import requests
import re
import time
from datetime import datetime

BLS_ARCHIVE = "https://www.bls.gov/news.release/archives"

TEST_DATES = [
    ("2024-01-11", "CPI", "cpi"),
    ("2024-01-05", "NFP", "empsit"),
    ("2023-06-13", "CPI", "cpi"),
    ("2022-05-11", "CPI", "cpi"),
    ("2020-01-14", "CPI", "cpi"),
]


def create_session():
    """Create a requests session that mimics a real browser."""
    session = requests.Session()

    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Cache-Control": "max-age=0",
    })

    return session


def test_with_session():
    """Test BLS access using a proper browser-like session."""
    print("=" * 60)
    print("BLS DIAGNOSTIC v2 — Session-based access")
    print("=" * 60)

    session = create_session()

    # Step 1: Visit the main BLS page first (get cookies)
    print("\nStep 1: Establishing session with www.bls.gov...")
    try:
        resp = session.get("https://www.bls.gov/", timeout=15)
        print(f"  Homepage: {resp.status_code} ({len(resp.text)} chars)")
        print(f"  Cookies: {dict(session.cookies)}")

        if resp.status_code == 403:
            print("  -> Still 403 on homepage")
            print()
            print("  Trying alternative: direct archive access...")
            # Some networks block the homepage but allow direct archive URLs
        elif resp.status_code == 200:
            print("  -> Session established")
    except Exception as e:
        print(f"  -> Error: {e}")

    # Step 2: Visit the schedule page (sets referer chain)
    print("\nStep 2: Visiting schedule page...")
    try:
        resp = session.get(
            "https://www.bls.gov/schedule/news_release/",
            timeout=15
        )
        print(f"  Schedule: {resp.status_code}")
    except Exception as e:
        print(f"  -> Error: {e}")

    time.sleep(1)

    # Step 3: Try archive URLs with proper referer
    print("\nStep 3: Testing archive URLs...")
    session.headers["Referer"] = "https://www.bls.gov/schedule/news_release/"
    session.headers["Sec-Fetch-Site"] = "same-origin"

    for date_str, event_name, bls_type in TEST_DATES:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        bls_date = dt.strftime("%m%d%Y")

        urls = [
            f"{BLS_ARCHIVE}/{bls_type}_{bls_date}.nr0.htm",
            f"{BLS_ARCHIVE}/{bls_type}_{bls_date}.htm",
        ]

        print(f"\n  {date_str} {event_name}:")
        for url in urls:
            try:
                resp = session.get(url, timeout=15)
                fname = url.split("/")[-1]

                if resp.status_code == 200 and len(resp.text) > 300:
                    # Check if it has actual CPI/NFP content
                    has_content = bool(re.search(
                        r'(?:Consumer Price Index|nonfarm payroll|unemployment rate)',
                        resp.text, re.IGNORECASE
                    ))
                    has_percent = bool(re.search(r'\d+\.?\d*\s*percent', resp.text))

                    print(f"    {resp.status_code} {len(resp.text):>6d} chars  {fname}")
                    print(f"    Content: {'YES' if has_content else 'NO'}  "
                          f"Percent values: {'YES' if has_percent else 'NO'}")

                    if has_content:
                        # Show a snippet of the actual content
                        match = re.search(
                            r'(Consumer Price Index[^.]{0,200}\.|'
                            r'nonfarm payroll[^.]{0,200}\.)',
                            resp.text, re.IGNORECASE
                        )
                        if match:
                            print(f"    Preview: {match.group()[:120]}...")
                        break
                elif resp.status_code == 403:
                    print(f"    403 BLOCKED  {fname}")
                elif resp.status_code == 404:
                    print(f"    404          {fname}")
                else:
                    print(f"    {resp.status_code} {len(resp.text):>6d}  {fname}")

            except Exception as e:
                print(f"    ERROR: {type(e).__name__}  {url.split('/')[-1]}")

        time.sleep(2)  # Be polite

    # Step 4: Test the current (non-archive) release page
    print("\n\nStep 4: Testing current release pages (non-archive)...")
    current_urls = [
        ("CPI current", "https://www.bls.gov/news.release/cpi.nr0.htm"),
        ("NFP current", "https://www.bls.gov/news.release/empsit.nr0.htm"),
    ]

    for label, url in current_urls:
        try:
            resp = session.get(url, timeout=15)
            has_content = bool(re.search(
                r'(?:Consumer Price Index|nonfarm payroll)',
                resp.text, re.IGNORECASE
            ))
            print(f"  {label}: {resp.status_code} ({len(resp.text)} chars) "
                  f"Content: {'YES' if has_content else 'NO'}")
        except Exception as e:
            print(f"  {label}: ERROR - {e}")

    # Step 5: Test JSON API (this uses the API key, different from HTML scraping)
    print("\n\nStep 5: Testing BLS JSON API (separate from HTML archive)...")
    try:
        api_url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
        payload = {
            "seriesid": ["CUUR0000SA0"],
            "startyear": "2024",
            "endyear": "2024",
        }
        resp = requests.post(api_url, json=payload, timeout=15)
        data = resp.json()
        status = data.get("status", "UNKNOWN")
        n_results = len(data.get("Results", {}).get("series", [{}])[0].get("data", []))
        print(f"  API status: {status}")
        print(f"  Data points: {n_results}")
        if status == "REQUEST_SUCCEEDED":
            print("  -> JSON API works (this is for headline values, not text)")
    except Exception as e:
        print(f"  API error: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("DIAGNOSIS")
    print("=" * 60)
    print("""
  If you're getting 403 on EVERYTHING (homepage + archives):
    -> BLS is blocking your IP entirely
    -> Try from a different network, VPN, or mobile hotspot
    -> Wait 24 hours and try again

  If homepage is 403 but archives work:
    -> The session approach fixed it
    -> Update BLS_Scrapper.py with the session-based fetcher below

  If homepage works but archives are 403:
    -> BLS is specifically blocking archive scraping
    -> May need to use the Wayback Machine as fallback

  If everything works here but the scraper still fails:
    -> The scraper's headers need updating
    -> Replace fetch_bls_text() with the session-based version
""")


def get_fixed_fetcher_code():
    """Print the fixed fetch_bls_text function to paste into BLS_Scrapper.py"""
    print("\n" + "=" * 60)
    print("FIXED fetch_bls_text() — paste this into BLS_Scrapper.py")
    print("=" * 60)
    print('''
# Add this near the top of the file, after imports:
_BLS_SESSION = None

def _get_bls_session():
    """Lazy-init a persistent session with browser-like headers."""
    global _BLS_SESSION
    if _BLS_SESSION is None:
        _BLS_SESSION = requests.Session()
        _BLS_SESSION.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "same-origin",
            "Referer": "https://www.bls.gov/schedule/news_release/",
        })
        # Warm up session with a lightweight page
        try:
            _BLS_SESSION.get("https://www.bls.gov/schedule/", timeout=10)
        except Exception:
            pass
    return _BLS_SESSION


# Replace the existing fetch_bls_text with this:
def fetch_bls_text(date_str: str, event_type: str) -> str | None:
    """
    Fetches and cleans BLS press release narrative for a given release date.
    Uses a persistent session with browser-like headers to avoid 403 blocks.
    Tries .nr0.htm -> .htm -> .nr0.txt -> .txt in order.
    Returns cleaned text (>=200 chars) or None.
    """
    bls_type = _EVENT_TO_BLS[event_type]
    session = _get_bls_session()

    for url in _bls_archive_urls(bls_type, date_str):
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code == 404:
                continue
            if resp.status_code == 403:
                log.debug(f"    403 blocked: {url.split('/')[-1]}")
                continue
            resp.raise_for_status()

            if len(resp.text) < 300:
                continue

            cleaned = clean_bls_text(resp.text)
            if len(cleaned) >= 200:
                log.info(f"    Text OK via {url.split('/')[-1]} ({len(cleaned)} chars)")
                return cleaned
            else:
                log.debug(f"    Cleaned too short ({len(cleaned)} chars)")

        except requests.RequestException as e:
            log.debug(f"    Request failed: {e}")
            continue

    log.warning(f"    No text found for {date_str} {event_type}")
    return None
''')


if __name__ == "__main__":
    test_with_session()
    get_fixed_fetcher_code()