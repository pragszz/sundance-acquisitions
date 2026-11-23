"""Fetch and cache the Wikipedia wikitext that lists each Sundance lineup (2014-2022).

2014 and 2015 keep their lineups on separate "List of films at the ..." pages;
2016-2022 list them on the main festival page. Wikitext is cached under
data/raw/wikipedia/ so parsing is reproducible and Wikipedia is hit only once.

Usage: python scripts/fetch_wikipedia.py [--force]
"""
import argparse
import json
import pathlib
import time
import urllib.parse
import urllib.request

YEARS = range(2014, 2023)
LIST_PAGE_YEARS = {2014, 2015}
API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "sundance-acquisitions-course-project/0.1 (academic coursework)"}
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "wikipedia"


def page_title(year: int) -> str:
    if year in LIST_PAGE_YEARS:
        return f"List of films at the {year} Sundance Film Festival"
    return f"{year} Sundance Film Festival"


def fetch_wikitext(title: str, retries: int = 5) -> dict:
    params = {"action": "parse", "page": title, "prop": "wikitext|revid",
              "format": "json", "redirects": 1}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                data = json.load(r)
            if "error" in data:
                raise RuntimeError(data["error"]["info"])
            return {"title": data["parse"]["title"], "revid": data["parse"]["revid"],
                    "wikitext": data["parse"]["wikitext"]["*"]}
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            wait = 10 * (attempt + 1)
            print(f"  rate-limited, waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {title}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        dest = OUT_DIR / f"{year}.json"
        if dest.exists() and not args.force:
            print(f"skip  {year}")
            continue
        data = fetch_wikitext(page_title(year))
        dest.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        print(f"saved {year}: {data['title']} (rev {data['revid']}, {len(data['wikitext']):,} chars)")
        time.sleep(3)


if __name__ == "__main__":
    main()
