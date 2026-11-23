"""Build data/analysis.csv: one row per usable festival film, features (known in January
of the festival year) + outcomes (IMDb today). Also writes data/prior_credits.csv, the
audit table of every earlier credit that went into a director / cast feature.

Leak-free rules enforced here (asserted before writing):
  * a prior credit must have IMDb startYear < fest_year (titles with unknown year are dropped)
  * the festival film itself is never its own prior credit (35 films carry IMDb year fest_year-1)
  * outcome columns are computed only from the festival film's own rating row

Column meanings: scripts/columns.py.   Training/evaluation rules: docs/AGENT_SPEC.md.
Usage: python scripts/build_analysis.py     (needs scripts 1-5 to have run)
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from columns import (FEATURES, GENRES, NULLABLE_FEATURES, OUTCOMES, RAW_HELPERS,  # noqa: E402
                     SECTIONS, ID_COLS)

ROOT = pathlib.Path(__file__).resolve().parent.parent
IMDB = ROOT / "data" / "raw" / "imdb"
MATCH = ROOT / "data" / "film_imdb_match.csv"
OUT = ROOT / "data" / "analysis.csv"
AUDIT = ROOT / "data" / "prior_credits.csv"

SHRINK_M = 1000           # main shrinkage strength (votes); variants below for sensitivity
SHRINK_VARIANTS = [250, 4000]
TOP_CAST = 3
CAST_CATEGORIES = {"actor", "actress"}
CHUNK = 5_000_000


def read_tsv(name, **kw):
    return pd.read_csv(IMDB / name, sep="\t", na_values="\\N", quoting=3, dtype=str, **kw)


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- loading
def load_films():
    m = pd.read_csv(MATCH)
    m = m[m.exclude_reason.isna()].copy()
    assert m.film_id.is_unique and m.tconst.is_unique
    return m[["film_id", "tconst", "fest_year", "section", "in_core", "title", "imdb_title"]]


def load_basics():
    b = read_tsv("title.basics.tsv.gz",
                 usecols=["tconst", "titleType", "startYear", "runtimeMinutes", "genres"])
    b = b[b.titleType.isin(["movie", "short"])].copy()
    b["year"] = pd.to_numeric(b.startYear, errors="coerce")
    b["runtime"] = pd.to_numeric(b.runtimeMinutes, errors="coerce")
    return b[["tconst", "titleType", "year", "runtime", "genres"]]


def load_ratings():
    r = pd.read_csv(IMDB / "title.ratings.tsv.gz", sep="\t", dtype={"tconst": str})
    return r.rename(columns={"averageRating": "rating", "numVotes": "votes"})


def festival_directors(films):
    crew = read_tsv("title.crew.tsv.gz", usecols=["tconst", "directors"]).dropna()
    fd = crew[crew.tconst.isin(films.tconst)]
    fd = fd.assign(nconst=fd.directors.str.split(",")).explode("nconst")[["tconst", "nconst"]]
    people = set(fd.nconst)
    # every directing credit of those people
    crew = crew[crew.directors.str.contains("|".join(sorted(people)), regex=True)]
    credits = crew.assign(nconst=crew.directors.str.split(",")).explode("nconst")[["tconst", "nconst"]]
    credits = credits[credits.nconst.isin(people)]
    return fd.rename(columns={"tconst": "film_tconst"}), credits


def festival_cast(films):
    fest = set(films.tconst)
    parts = []
    for ch in read_tsv("title.principals.tsv.gz", usecols=["tconst", "ordering", "nconst", "category"],
                       chunksize=CHUNK):
        parts.append(ch[ch.tconst.isin(fest) & ch.category.isin(CAST_CATEGORIES)])
    fc = pd.concat(parts)
    fc["ordering"] = fc.ordering.astype(int)
    fc = fc.sort_values(["tconst", "ordering"]).groupby("tconst").head(TOP_CAST)
    people = set(fc.nconst)
    parts = []
    for ch in read_tsv("title.principals.tsv.gz", usecols=["tconst", "nconst", "category"],
                       chunksize=CHUNK):
        parts.append(ch[ch.nconst.isin(people) & ch.category.isin(CAST_CATEGORIES)][["tconst", "nconst"]])
    credits = pd.concat(parts).drop_duplicates()
    return fc[["tconst", "nconst", "ordering"]].rename(columns={"tconst": "film_tconst"}), credits


# ---------------------------------------------------------------- prior credits
def prior_credits(films, film_people, credits, basics, ratings, role):
    """All earlier credits of each (film, person). One row per (film_id, nconst, prior_tconst)."""
    fp = film_people.merge(films[["film_id", "tconst", "fest_year"]],
                           left_on="film_tconst", right_on="tconst").drop(columns="tconst")
    pc = fp.merge(credits.rename(columns={"tconst": "prior_tconst"}), on="nconst")
    pc = pc.merge(basics[["tconst", "titleType", "year"]].rename(columns={"tconst": "prior_tconst"}),
                  on="prior_tconst")                               # movie or short only
    pc = pc[pc.year.notna() & (pc.year < pc.fest_year) & (pc.prior_tconst != pc.film_tconst)]
    pc = pc.merge(ratings.rename(columns={"tconst": "prior_tconst"}), on="prior_tconst", how="left")
    pc["votes"] = pc.votes.fillna(0)                               # unrated = no audience
    pc["role"] = role
    return pc[["film_id", "fest_year", "role", "nconst", "prior_tconst", "titleType", "year",
               "votes", "rating"]]


def aggregate(films, film_people, pc, prefix):
    """Per-film track-record features from prior credits (feature films only, except shorts count)."""
    people = film_people.merge(films[["film_id", "tconst"]], left_on="film_tconst", right_on="tconst")
    out = pd.DataFrame({"film_id": films.film_id})
    n_people = people.groupby("film_id").nconst.nunique()
    feats = pc[pc.titleType == "movie"]
    shorts = pc[pc.titleType == "short"]

    per_person = feats.groupby(["film_id", "nconst"]).prior_tconst.nunique()
    max_prior = per_person.groupby("film_id").max()
    union = feats.drop_duplicates(["film_id", "prior_tconst"])     # co-directors share credits once
    g = union.groupby("film_id")
    agg = pd.DataFrame({
        "max_votes": g.votes.max(),
        "mean_log_votes": g.votes.apply(lambda v: np.log1p(v).mean()),
        "mean_rating": g.rating.mean(),                            # NaN-skipping: rated films only
        "first_year": g.year.min(),
    })
    out = out.merge(agg, on="film_id", how="left")
    out["n_people"] = out.film_id.map(n_people).fillna(0).astype(int)
    out["max_n_prior"] = out.film_id.map(max_prior).fillna(0).astype(int)
    out["max_votes"] = out.max_votes.fillna(0)
    out["mean_log_votes"] = out.mean_log_votes.fillna(0)
    if prefix == "dir":
        out["n_prior_shorts"] = out.film_id.map(
            shorts.groupby(["film_id", "nconst"]).prior_tconst.nunique().groupby("film_id").max()
        ).fillna(0).astype(int)
    return out


# ---------------------------------------------------------------- main
def main():
    films = load_films()
    log(f"{len(films)} usable films")
    basics = load_basics()
    ratings = load_ratings()

    log("directors ...")
    fdir, dcred = festival_directors(films)
    log("cast (two passes over title.principals) ...")
    fcast, ccred = festival_cast(films)

    pc_dir = prior_credits(films, fdir, dcred, basics, ratings, "director")
    pc_cast = prior_credits(films, fcast, ccred, basics, ratings, "cast")

    d = aggregate(films, fdir, pc_dir, "dir").rename(columns={
        "n_people": "n_directors", "max_n_prior": "dir_n_prior", "max_votes": "dir_max_votes",
        "mean_log_votes": "dir_mean_log_votes", "mean_rating": "dir_mean_rating",
        "first_year": "dir_first_year", "n_prior_shorts": "dir_n_prior_shorts"})
    c = aggregate(films, fcast, pc_cast, "cast").rename(columns={
        "n_people": "cast_n", "max_n_prior": "cast_max_n_prior", "max_votes": "cast_max_votes",
        "mean_log_votes": "cast_mean_log_votes", "mean_rating": "cast_mean_rating",
        "first_year": "cast_first_year"})

    df = films.merge(d, on="film_id").merge(c, on="film_id")
    df["dir_debut"] = (df.dir_n_prior == 0).astype(int)
    df["dir_log_max_votes"] = np.log1p(df.dir_max_votes)
    df["dir_years_since_first"] = (df.fest_year - df.dir_first_year).fillna(0)
    df["has_cast"] = (df.cast_n > 0).astype(int)
    df["cast_log_max_votes"] = np.log1p(df.cast_max_votes)

    # film info
    fb = basics.set_index("tconst")
    df["runtime"] = df.tconst.map(fb.runtime)
    genres = df.tconst.map(fb.genres).fillna("")
    for g in GENRES:
        df[f"genre_{g.lower()}"] = genres.str.split(",").apply(lambda gs, g=g: int(g in gs))
    doc_section = df.section.isin(["US Documentary", "World Documentary", "Doc Premieres"])
    df["is_doc"] = (doc_section | genres.str.contains("Documentary")).astype(int)
    for s in SECTIONS:
        df["sec_" + s.lower().replace(" ", "_")] = (df.section == s).astype(int)
    df["world_section"] = df.section.isin(["World Dramatic", "World Documentary"]).astype(int)

    # outcomes (festival film's own rating row only)
    rr = ratings.set_index("tconst")
    df["num_votes"] = df.tconst.map(rr.votes).astype(int)
    df["avg_rating"] = df.tconst.map(rr.rating)
    df["log_votes"] = np.log1p(df.num_votes)
    core = df[df.in_core]
    mu = core.groupby("fest_year").log_votes.mean()
    sd = core.groupby("fest_year").log_votes.std()
    df["log_votes_z"] = (df.log_votes - df.fest_year.map(mu)) / df.fest_year.map(sd)
    C = core.avg_rating.mean()

    def shrink(m):
        return (df.num_votes * df.avg_rating + m * C) / (df.num_votes + m)

    df["shrunk_rating"] = shrink(SHRINK_M)
    for m in SHRINK_VARIANTS:
        df[f"shrunk_rating_m{m}"] = shrink(m)

    # ------------------------------------------------------------ checks
    audit = pd.concat([pc_dir, pc_cast])
    assert (audit.year < audit.fest_year).all(), "prior credit not before festival"
    own = audit.merge(films[["film_id", "tconst"]], on="film_id")
    assert (own.prior_tconst != own.tconst).all(), "film counted as its own prior credit"
    assert df.film_id.is_unique and len(df) == len(films)
    assert ((df.dir_debut == 1) == (df.dir_n_prior == 0)).all()
    missing = df[FEATURES].isna().sum()
    bad = missing[(missing > 0) & ~missing.index.isin(NULLABLE_FEATURES)]
    assert bad.empty, f"unexpected NaN features: {bad.to_dict()}"
    assert not set(OUTCOMES) & set(FEATURES), "outcome listed as feature"
    assert df[OUTCOMES].notna().all().all()

    cols = ID_COLS + FEATURES + RAW_HELPERS + OUTCOMES
    df[cols].to_csv(OUT, index=False)

    # audit table with names, for spot checks and Q&A
    names = read_tsv("name.basics.tsv.gz", usecols=["nconst", "primaryName"])
    names = names[names.nconst.isin(set(audit.nconst))]
    titles = read_tsv("title.basics.tsv.gz", usecols=["tconst", "primaryTitle"])
    titles = titles[titles.tconst.isin(set(audit.prior_tconst))]
    audit = (audit.merge(names, on="nconst", how="left")
                  .merge(titles.rename(columns={"tconst": "prior_tconst", "primaryTitle": "prior_title"}),
                         on="prior_tconst", how="left"))
    audit.sort_values(["film_id", "role", "nconst", "year"]).to_csv(AUDIT, index=False)

    # ------------------------------------------------------------ summary
    log(f"\nwrote {OUT.relative_to(ROOT)}: {len(df)} rows x {len(cols)} cols "
        f"({df.in_core.sum()} core) | {AUDIT.relative_to(ROOT)}: {len(audit):,} prior credits")
    log(f"shrinkage prior C = {C:.3f} (mean rating of core films), m = {SHRINK_M}")
    log("rows per year (core): " + str(core.groupby('fest_year').size().to_dict()))
    log(f"debut directors: {df.dir_debut.mean():.0%} | docs: {df.is_doc.mean():.0%} | "
        f"films with cast: {df.has_cast.mean():.0%}")
    log("NaN in nullable features: " + str(df[NULLABLE_FEATURES].isna().sum().to_dict()))


if __name__ == "__main__":
    main()
