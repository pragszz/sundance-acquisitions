"""Match every festival film in data/lineups.csv to an IMDb title (tconst).

Methods, tried in order (first hit wins):
  manual          data/manual_matches.csv (film_id, imdb_id, note); imdb_id may be blank = "no match"
  wikidata        Wikipedia link -> Wikidata P345 (scripts/fetch_wikidata_ids.py), ID must exist in IMDb
  title_director  normalised title (primary or original) + IMDb year within fest_year +/-1
                  + at least one IMDb director's surname appears in the Wikipedia director string
  director_year   (retitled films) a director's only IMDb feature with year within fest_year +/-1

For every match, director_ok records whether IMDb's directors agree with Wikipedia's,
so the wikidata matches are checked too. Output: data/film_imdb_match.csv

Usage: python scripts/match_imdb.py
"""
import pathlib
import re
import unicodedata

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
IMDB = ROOT / "data" / "raw" / "imdb"
LINEUPS = ROOT / "data" / "lineups.csv"
WIKIDATA = ROOT / "data" / "raw" / "wikidata_imdb.csv"
MANUAL = ROOT / "data" / "manual_matches.csv"
OUT = ROOT / "data" / "film_imdb_match.csv"
FILM_TYPES = {"movie", "tvMovie", "tvSpecial", "tvMiniSeries", "tvSeries", "video"}
# Sundance titles that IMDb treats as TV: votes are not comparable to feature films,
# so they are kept in the match table but flagged for exclusion from modelling.
TV_TYPES = {"tvSpecial", "tvMiniSeries", "tvSeries", "tvEpisode", "tvMovie"}


def ascii_lower(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def norm_title(s: str) -> str:
    s = ascii_lower(s).replace("&", "and")
    s = re.sub(r"^(the|a|an) ", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def split_people(s: str) -> list:
    parts = re.split(r",|&| and ", ascii_lower(s))
    return [re.sub(r"[^a-z\s\-']", "", p).strip() for p in parts if p.strip()]


def surname(name: str) -> str:
    toks = [t for t in re.split(r"[\s\-]+", ascii_lower(name)) if t not in {"jr", "jr.", "sr", "iii", "ii"}]
    return re.sub(r"[^a-z']", "", toks[-1]) if toks else ""


def read_tsv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(IMDB / name, sep="\t", na_values="\\N", quoting=3, dtype=str, **kw)


def main() -> None:
    lineups = pd.read_csv(LINEUPS)
    wd = pd.read_csv(WIKIDATA)[["wiki_page", "imdb_id"]]
    lineups = lineups.merge(wd, on="wiki_page", how="left")

    print("loading IMDb ...")
    basics = read_tsv("title.basics.tsv.gz",
                      usecols=["tconst", "titleType", "primaryTitle", "originalTitle", "startYear"])
    basics = basics[basics.titleType.isin(FILM_TYPES)]
    basics["year"] = pd.to_numeric(basics.startYear, errors="coerce")
    crew = read_tsv("title.crew.tsv.gz", usecols=["tconst", "directors"]).dropna()
    crew = crew[crew.tconst.isin(basics.tconst)]
    crew_long = crew.assign(nconst=crew.directors.str.split(",")).explode("nconst")[["tconst", "nconst"]]

    # people whose surname appears in any Wikipedia director string (keeps name.basics small)
    wiki_people = {p for s in lineups.wiki_director.fillna("") for p in split_people(s)}
    wiki_surnames = {surname(p) for p in wiki_people if surname(p)}
    names = read_tsv("name.basics.tsv.gz", usecols=["nconst", "primaryName"]).dropna()
    names["surname"] = names.primaryName.map(surname)
    names = names[names.surname.isin(wiki_surnames)]
    names["full"] = names.primaryName.map(lambda n: re.sub(r"[^a-z\s\-']", "", ascii_lower(n)).strip())

    dir_names = crew_long.merge(names[["nconst", "surname", "full"]], on="nconst")
    title_dir_surnames = dir_names.groupby("tconst").surname.agg(set).to_dict()

    def director_ok(tconst: str, wiki_director: str):
        s = title_dir_surnames.get(tconst)
        if not s or not isinstance(wiki_director, str) or not wiki_director:
            return pd.NA
        wiki_s = {surname(p) for p in split_people(wiki_director)}
        return bool(s & wiki_s)

    valid_ids = set(basics.tconst)
    manual = pd.read_csv(MANUAL, dtype=str) if MANUAL.exists() else pd.DataFrame(columns=["film_id", "imdb_id", "note"])
    manual_map = dict(zip(manual.film_id, manual.imdb_id))

    # title index: normalised primary + original title
    tidx = pd.concat([basics.assign(k=basics.primaryTitle.map(norm_title)),
                      basics.assign(k=basics.originalTitle.map(norm_title))]).drop_duplicates(["tconst", "k"])
    tidx = tidx[["k", "tconst", "year", "primaryTitle"]]

    # director index for retitled films: full-name match to IMDb person, then their titles
    full_to_nconst = names.groupby("full").nconst.agg(list).to_dict()
    titles_by_nconst = crew_long.merge(basics[["tconst", "year", "primaryTitle", "titleType"]], on="tconst")
    titles_by_nconst = titles_by_nconst[titles_by_nconst.titleType == "movie"]
    tb = titles_by_nconst.groupby("nconst")

    rows = []
    for r in lineups.itertuples():
        out = {"film_id": r.film_id, "tconst": None, "match_method": None, "n_candidates": 0}
        if r.film_id in manual_map:
            out.update(tconst=manual_map[r.film_id] if isinstance(manual_map[r.film_id], str) else None,
                       match_method="manual")
        elif isinstance(r.imdb_id, str) and r.imdb_id in valid_ids:
            out.update(tconst=r.imdb_id, match_method="wikidata", n_candidates=1)
        else:
            cand = tidx[(tidx.k == norm_title(r.title)) & ((tidx.year - r.fest_year).abs() <= 1)]
            cand = cand.drop_duplicates("tconst")
            out["n_candidates"] = len(cand)
            ok = [t for t in cand.tconst if director_ok(t, r.wiki_director) is True]
            if len(ok) == 1:
                out.update(tconst=ok[0], match_method="title_director")
            elif not ok:
                # retitled: director's only feature in the window
                found = set()
                for p in split_people(r.wiki_director or ""):
                    for n in full_to_nconst.get(p, []):
                        if n in tb.groups:
                            g = tb.get_group(n)
                            found |= set(g[(g.year - r.fest_year).abs() <= 1].tconst)
                if len(found) == 1:
                    out.update(tconst=found.pop(), match_method="director_year")
        if out["tconst"]:
            out["director_ok"] = director_ok(out["tconst"], r.wiki_director)
        rows.append(out)

    m = pd.DataFrame(rows).merge(basics[["tconst", "titleType", "primaryTitle", "startYear"]], on="tconst", how="left")
    m = lineups[["film_id", "fest_year", "section", "in_core", "title", "wiki_director"]].merge(m, on="film_id")
    m.rename(columns={"primaryTitle": "imdb_title", "startYear": "imdb_year", "titleType": "imdb_type"}, inplace=True)
    m["exclude_reason"] = pd.NA
    m.loc[m.tconst.isna(), "exclude_reason"] = "no IMDb match"
    m.loc[m.imdb_type.isin(TV_TYPES), "exclude_reason"] = "TV title on IMDb"
    m = m.merge(manual[["film_id", "note"]].rename(columns={"note": "match_note"}), on="film_id", how="left")
    m.to_csv(OUT, index=False)

    print(f"wrote {OUT.relative_to(ROOT)}")
    print(m.match_method.value_counts(dropna=False).to_string())
    print("\ndirector check by method (True / False / unknown):")
    print(m.groupby(m.match_method.fillna("none")).director_ok.apply(
        lambda s: f"{(s == True).sum()} / {(s == False).sum()} / {s.isna().sum()}").to_string())
    print("\nmatch rate by section:")
    print(m.groupby("section").tconst.apply(lambda s: f"{s.notna().mean():.0%} ({s.notna().sum()}/{len(s)})").to_string())
    print(f"\noverall: {m.tconst.notna().mean():.1%} | core sections: {m[m.in_core].tconst.notna().mean():.1%}")
    print("\nexcluded:", m.exclude_reason.value_counts().to_dict())
    usable = m[m.exclude_reason.isna()]
    print(f"usable for modelling: {len(usable)} films ({usable.in_core.sum()} in core sections)")


if __name__ == "__main__":
    main()
