"""Step 1 of IMDb matching: Wikipedia film page -> Wikidata item -> IMDb ID (property P345).

Reads data/lineups.csv (wiki_page column), writes data/raw/wikidata_imdb.csv with
columns wiki_page, wiki_resolved, wikidata_id, imdb_id. Films without a Wikipedia
link, or whose Wikidata item has no IMDb ID, are left for the title-matching fallback.

Usage: python scripts/fetch_wikidata_ids.py
"""
import json
import pathlib
import time
import urllib.parse
import urllib.request

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINEUPS = ROOT / "data" / "lineups.csv"
OUT = ROOT / "data" / "raw" / "wikidata_imdb.csv"
UA = {"User-Agent": "sundance-acquisitions-course-project/0.1 (academic coursework)"}
BATCH = 50


def get_json(base: str, params: dict, retries: int = 5) -> dict:
    url = base + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("too many retries")


def wikipedia_to_wikidata(pages: list) -> dict:
    """Map each Wikipedia title (as linked) to (resolved title, Wikidata QID)."""
    out = {}
    for i in range(0, len(pages), BATCH):
        chunk = pages[i:i + BATCH]
        d = get_json("https://en.wikipedia.org/w/api.php",
                     {"action": "query", "titles": "|".join(chunk), "prop": "pageprops",
                      "ppprop": "wikibase_item", "redirects": 1, "format": "json"})
        q = d["query"]
        alias = {}
        for step in q.get("normalized", []) + q.get("redirects", []):
            alias[step["from"]] = step["to"]
        resolved = {}
        for p in q["pages"].values():
            resolved[p["title"]] = p.get("pageprops", {}).get("wikibase_item")
        for t in chunk:
            r = t
            while r in alias:
                r = alias[r]
            out[t] = (r, resolved.get(r))
        time.sleep(1)
    return out


def wikidata_to_imdb(qids: list) -> dict:
    out = {}
    for i in range(0, len(qids), BATCH):
        chunk = qids[i:i + BATCH]
        d = get_json("https://www.wikidata.org/w/api.php",
                     {"action": "wbgetentities", "ids": "|".join(chunk), "props": "claims",
                      "format": "json"})
        for qid, ent in d["entities"].items():
            claims = ent.get("claims", {}).get("P345", [])
            ids = [c["mainsnak"].get("datavalue", {}).get("value") for c in claims]
            ids = [x for x in ids if x and x.startswith("tt")]
            out[qid] = ids[0] if ids else None
        time.sleep(1)
    return out


def main() -> None:
    lineups = pd.read_csv(LINEUPS)
    pages = sorted(lineups["wiki_page"].dropna().unique())
    print(f"{len(pages)} linked Wikipedia pages")
    wp = wikipedia_to_wikidata(pages)
    qids = sorted({q for _, q in wp.values() if q})
    print(f"{len(qids)} resolved to Wikidata items")
    imdb = wikidata_to_imdb(qids)
    rows = [{"wiki_page": p, "wiki_resolved": r, "wikidata_id": q, "imdb_id": imdb.get(q) if q else None}
            for p, (r, q) in wp.items()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {df.imdb_id.notna().sum()} of {len(df)} pages have an IMDb ID")


if __name__ == "__main__":
    main()
