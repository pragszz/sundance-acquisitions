"""Parse cached Wikipedia wikitext into data/lineups.csv (one row per film per festival).

Sections kept (canonical name <- headings that map to it):
    US Dramatic        <- "U.S. Dramatic (Competition)"
    US Documentary     <- "U.S. Documentary (Competition)"
    World Dramatic     <- "World Cinema Dramatic (Competition)"
    World Documentary  <- "World Cinema Documentary (Competition)"
    Premieres          <- "Premieres"
    Doc Premieres      <- "Documentary Premieres"
    NEXT               <- "Next" / "NEXT"
    Midnight           <- "Midnight", "Park City at Midnight"

in_core = True for the six sections Wikipedia lists in every year 2014-2022
(4 competitions, Premieres, Midnight). NEXT is missing for 2016 and 2018 and
Doc Premieres for 2016, 2017, 2021 and 2022, so those rows are kept but flagged
for robustness checks only.

A film listed in two sections of the same year is kept once, in the
higher-priority section (competition > Midnight > NEXT > Premieres > Doc Premieres);
the other section is recorded in also_listed_in.

2014-2015 pages list films in wikitables; 2016-2022 pages use bullet lists
("''Title'' by Director" or "''Title'', directed by Director").

Usage: python scripts/build_lineups.py   (run scripts/fetch_wikipedia.py first)
"""
import html
import json
import pathlib
import re

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "wikipedia"
OUT = ROOT / "data" / "lineups.csv"
YEARS = range(2014, 2023)

SECTION_PATTERNS = [
    ("US Dramatic", r"^u\.?s\.? dramatic( competition)?$"),
    ("US Documentary", r"^u\.?s\.? documentary( competition)?$"),
    ("World Dramatic", r"^world cinema dramatic( competition)?$"),
    ("World Documentary", r"^world cinema documentary( competition)?$"),
    ("Premieres", r"^premieres$"),
    ("Doc Premieres", r"^documentary premieres$"),
    ("NEXT", r"^next$"),
    ("Midnight", r"^(park city at )?midnight$"),
]
SECTION_ABBR = {"US Dramatic": "usdram", "US Documentary": "usdoc", "World Dramatic": "wdram",
                "World Documentary": "wdoc", "Premieres": "prem", "Doc Premieres": "dprem",
                "NEXT": "next", "Midnight": "mid"}
CORE_SECTIONS = {"US Dramatic", "US Documentary", "World Dramatic", "World Documentary",
                 "Premieres", "Midnight"}
PRIORITY = ["US Dramatic", "US Documentary", "World Dramatic", "World Documentary",
            "Midnight", "NEXT", "Premieres", "Doc Premieres"]

HEADING = re.compile(r"^(={2,4})\s*(.*?)\s*\1\s*$", re.M)
TITLE = re.compile(r"''(?!')(.+?)''(?!')")
LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S)
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")


def canonical_section(heading: str):
    h = heading.strip().lower()
    for name, pat in SECTION_PATTERNS:
        if re.match(pat, h):
            return name
    return None


def unlink(text: str) -> str:
    """[[target|label]] -> label, [[target]] -> target."""
    return LINK.sub(lambda m: m.group(2) or m.group(1), text)


def clean(text: str) -> str:
    text = REF.sub("", text)
    text = TEMPLATE.sub("", text)
    text = unlink(text).replace("'''", "").replace("''", "")
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip(" ,;.")


def parse_title(fragment: str):
    """Return (title, wiki_link_target or None) from the first italic span."""
    m = TITLE.search(fragment)
    if not m:
        return None, None
    inner = m.group(1)
    link = LINK.search(inner)
    target = link.group(1).strip() if link else None
    title = clean(inner)
    return title, target


def director_from_bullet(line: str, title_end: int) -> str:
    rest = REF.sub("", line[title_end:])
    m = re.search(r"\bby\s+(.*)$", rest)
    if not m:
        return ""
    d = clean(m.group(1))
    # drop trailing notes like "festival titled X" or "(premiered as ...)"
    d = re.split(r"\s+(?:festival titled|\(|;)", d)[0]
    return d.strip(" ,.")


def parse_section(body: str):
    films = []
    if "{|" in body:  # wikitable: rows separated by "|-", cells by "||"
        for row in body.split("|-"):
            row = row.strip()
            if not row.startswith("|") or row.startswith("|}") or row.startswith("{|"):
                continue
            cells = [c.strip() for c in row.lstrip("|").split("||")]
            title, target = parse_title(cells[0])
            if not title:
                continue
            director = clean(cells[1]) if len(cells) > 1 else ""
            films.append((title, target, director))
    else:
        for line in body.splitlines():
            if not line.lstrip().startswith("*"):
                continue
            m = TITLE.search(line)
            if not m:
                continue
            title, target = parse_title(line)
            films.append((title, target, director_from_bullet(line, m.end())))
    return films


def parse_year(year: int):
    wikitext = json.loads((RAW / f"{year}.json").read_text())["wikitext"]
    heads = list(HEADING.finditer(wikitext))
    rows = []
    for i, h in enumerate(heads):
        section = canonical_section(h.group(2))
        if not section:
            continue
        level = len(h.group(1))
        # section body runs until the next heading of the same or higher level
        end = len(wikitext)
        for nxt in heads[i + 1:]:
            if len(nxt.group(1)) <= level:
                end = nxt.start()
                break
        body = wikitext[h.end():end]
        for title, target, director in parse_section(body):
            rows.append({"fest_year": year, "section": section, "section_raw": h.group(2).strip(),
                         "title": title, "wiki_director": director, "wiki_page": target})
    return rows


def main() -> None:
    rows = [r for y in YEARS for r in parse_year(y)]
    df = pd.DataFrame(rows)
    df["order"] = range(len(df))  # page order, used for stable film_ids
    df["prio"] = df["section"].map(PRIORITY.index)
    # one row per film per festival: keep highest-priority section, remember the others
    key = ["fest_year", "title"]
    others = (df.groupby(key)["section"]
                .apply(lambda s: "; ".join(sorted(set(s), key=PRIORITY.index)[1:])))
    before = len(df)
    df = df.sort_values(["prio", "order"]).drop_duplicates(subset=key).sort_values("order")
    df = df.merge(others.rename("also_listed_in").reset_index(), on=key)
    df["also_listed_in"] = df["also_listed_in"].replace("", pd.NA)
    df["in_core"] = df["section"].isin(CORE_SECTIONS)
    df["film_id"] = (df["fest_year"].astype(str) + "_" + df["section"].map(SECTION_ABBR) + "_"
                     + (df.groupby(["fest_year", "section"]).cumcount() + 1).astype(str).str.zfill(2))
    cols = ["film_id", "fest_year", "section", "in_core", "title", "wiki_director", "wiki_page",
            "also_listed_in", "section_raw"]
    df[cols].to_csv(OUT, index=False)
    print(f"wrote {len(df)} films to {OUT.relative_to(ROOT)} "
          f"({before - len(df)} cross-listed duplicates merged; {df.in_core.sum()} in core sections)")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.pivot_table(index="fest_year", columns="section", values="film_id",
                             aggfunc="count", fill_value=0, margins=True))


if __name__ == "__main__":
    main()
