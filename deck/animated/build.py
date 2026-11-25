"""Build deck/animated/sundance_animated.html: the "Ten Bids in Park City" story with animated
Plotly charts. One offline file (data, fonts and Plotly.js embedded).

Every number comes from data/ and results/, through the same code as the team deck
(deck/build_deck.py), so the two decks cannot disagree.
Usage: python deck/animated/build.py     then open deck/animated/sundance_animated.html
Keys:  right / space / click = next, left = back, R = replay, N = notes, F = full screen
PDF:   open sundance_animated.html?print in Chrome and print (every slide in its final state)
Fonts: Marcellus and Hanken Grotesk (SIL Open Font License).
"""
import base64
import json
import pathlib
import sys

import pandas as pd
from plotly.offline import get_plotlyjs

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE.parent), str(ROOT / "scripts")]
import build_deck as bd  # noqa: E402
import columns as col  # noqa: E402
import evaluate as ev  # noqa: E402

NAMES = {   # the 35 clues, short enough for the sunburst
    "n_directors": "Directors", "dir_n_prior": "Earlier films", "dir_debut": "First feature",
    "dir_n_prior_shorts": "Shorts", "dir_log_max_votes": "Best film", "dir_mean_log_votes": "Typical film",
    "dir_mean_rating": "Ratings", "dir_years_since_first": "Years active", "cast_n": "Actors",
    "has_cast": "Any cast", "cast_max_n_prior": "Earlier films", "cast_log_max_votes": "Best film",
    "cast_mean_log_votes": "Typical film", "cast_mean_rating": "Ratings", "runtime": "Runtime",
    "is_doc": "Documentary", "world_section": "World section",
}


def clues():
    def label(f):
        if f in NAMES:
            return NAMES[f]
        return f.split("_", 1)[1].replace("_", " ").title().replace("Us ", "US ").replace("Next", "NEXT").replace("Documentary", "Docs")
    groups = {"Director": col.DIRECTOR_FEATURES, "Cast": col.CAST_FEATURES,
              "Film": col.FILM_FEATURES + col.GENRE_FEATURES, "Section": col.SECTION_FEATURES}
    assert sum(map(len, groups.values())) == len(col.FEATURES) == 35
    return {g: [label(f) for f in fs] for g, fs in groups.items()}


def films19():
    """Every 2019 core film: outcomes, director-fame rank, and who picked it."""
    core = ev.load_analysis()
    core = core[core.in_core & (core.fest_year == bd.SHOWCASE_YEAR)]
    f = core.sort_values(["dir_max_votes", "cast_max_votes"], ascending=False).reset_index(drop=True)
    pred = pd.read_csv(ROOT / "results" / "predictions.csv")
    pred = pred[(pred.test_year == bd.SHOWCASE_YEAR) & pred.picked]
    rank = {a: dict(zip(g.film_id, g["rank"])) for a, g in pred.groupby("approach")}
    top = {o: ev.oracle_ids(core, t) for o, t in ev.TARGETS.items()}
    assert core.avg_rating.notna().all()
    return [{"t": r.title, "s": r.section, "v": int(r.num_votes), "q": float(r.shrunk_rating),
             "r": float(r.avg_rating), "doc": int(r.is_doc), "deb": int(r.dir_debut), "f": i + 1,
             "hp": r.film_id in top["popularity"], "hq": r.film_id in top["quality"],
             **{k: int(rank[a][r.film_id]) if r.film_id in rank[a] else 0
                for k, a in (("D", "baseline"), ("A", "A_ridge"), ("B", "B_ridge"))}}
            for i, r in enumerate(f.itertuples())]


def doc_counts():
    core = ev.load_analysis()
    pred = pd.read_csv(ROOT / "results" / "predictions.csv")
    p = pred[pred.picked].merge(core[["film_id", "is_doc"]], on="film_id")
    return {a: int(p[p.approach == m].is_doc.sum()) for a, m in (("A", "A_ridge"), ("B", "B_ridge"))}


def learned():
    coef = pd.read_csv(ROOT / "results" / "coefficients.csv")
    m = coef.groupby(["approach", "feature"]).coef.mean()
    keep = [("cast_mean_log_votes", "Famous cast, typical film"), ("cast_log_max_votes", "Famous cast, best film"),
            ("dir_log_max_votes", "Famous director, best film"), ("dir_debut", "First-time director"),
            ("genre_horror", "Horror"), ("sec_midnight", "Midnight section"), ("is_doc", "Documentary"),
            ("runtime", "Longer runtime")]
    return [{"f": n, "a": float(m["A_ridge", f]), "b": float(m["B_ridge", f])} for f, n in keep]


def main():
    res = bd.results_facts()
    facts = bd.facts()
    f19 = films19()
    # the mountain slide states these in words: fail if the data changes
    by_title = {d["t"]: d for d in f19}
    votes = sorted((d["v"] for d in f19), reverse=True)
    assert by_title["I Am Mother"]["f"] == 57 and by_title["I Am Mother"]["deb"]
    assert by_title["I Am Mother"]["v"] == votes[1]
    assert by_title["The Farewell"]["f"] == 33 and by_title["Fighting with My Family"]["f"] == 11
    far = by_title["The Farewell"]
    assert far["hp"] and far["hq"] and not (far["D"] or far["A"] or far["B"]) and not far["doc"]
    hits = lambda k, h: sum(1 for d in f19 if d[k] and d[h])
    data = {"years": facts["years"], "match": facts["match"], "n": facts["n"], "train": facts["train"],
            "per_year": facts["per_year"], "debuts": facts["debuts"], "res": res, "f19": f19,
            "clues": clues(), "docs": doc_counts(), "learned": learned(),
            "hits": {"D": hits("D", "hp"), "A": hits("A", "hp"), "B": hits("B", "hq")}}
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for token, name in (("%%MARCELLUS%%", "marcellus.woff2"), ("%%HANKEN%%", "hanken-grotesk.woff2")):
        html = html.replace(token, base64.b64encode((HERE / "fonts" / name).read_bytes()).decode())
    html = html.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    html = html.replace("%%PLOTLYJS%%", get_plotlyjs().replace("</script", "<\\/script"))
    out = HERE / "sundance_animated.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
