"""Build deck/animated/sundance_animated.html: "Ten Bids in Park City" in 10 slides. One offline file.

Slides 4, 5 and 6 are in deck/animated/template.html. Slides 1, 3, 7, 8 and 9 are read from the team
deck (deck/template.html, deck/charts.py) at build time; 2 and 10 merge two of its slides each.

Every number comes from data/ and results/, through the same code as the team deck
(deck/build_deck.py), so the two decks cannot disagree.
Usage: python deck/animated/build.py     then open deck/animated/sundance_animated.html in Chrome
       and press Present (or F5). Presenter view opens notes and a timer in a second window.
Keys:  right / space / click = next, left = back, R = replay the slide, Esc = leave the slideshow
PDF:   open sundance_animated.html?print in Chrome and print (every slide in its final state)
Fonts: Archivo and Space Mono, from deck/fonts (SIL Open Font License).
"""
import base64
import json
import pathlib
import re
import sys

import pandas as pd
from plotly.offline import get_plotlyjs

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE.parent), str(ROOT / "scripts")]
import build_deck as bd  # noqa: E402
import charts  # noqa: E402
import evaluate as ev  # noqa: E402


def core_films():
    films = ev.load_analysis()
    return films[films.in_core]


def films19(core):
    """Every 2019 core film: clues, outcomes, director-fame rank, and who picked it."""
    f = core[core.fest_year == bd.SHOWCASE_YEAR]
    top = {o: ev.oracle_ids(f, t) for o, t in ev.TARGETS.items()}
    f = f.sort_values(["dir_max_votes", "cast_max_votes"], ascending=False).reset_index(drop=True)
    pred = pd.read_csv(ROOT / "results" / "predictions.csv")
    pred = pred[(pred.test_year == bd.SHOWCASE_YEAR) & pred.picked]
    rank = {a: dict(zip(g.film_id, g["rank"])) for a, g in pred.groupby("approach")}
    return [{"t": r.title, "s": r.section, "v": int(r.num_votes), "q": float(r.shrunk_rating),
             "r": float(r.avg_rating), "doc": int(r.is_doc), "deb": int(r.dir_debut), "f": i + 1,
             "dv": int(r.dir_max_votes), "cv": int(r.cast_max_votes), "m": float(r.runtime),
             "hp": r.film_id in top["popularity"], "hq": r.film_id in top["quality"],
             **{k: int(rank[a][r.film_id]) if r.film_id in rank[a] else 0
                for k, a in (("D", "baseline"), ("A", "A_ridge"), ("B", "B_ridge"))}}
            for i, r in enumerate(f.itertuples())]


def check_words(f19):
    """The slides state these in words: fail if the data changes."""
    by = {d["t"]: d for d in f19}
    far = by["The Farewell"]
    assert far["f"] == 33 and by["Fighting with My Family"]["f"] == 11
    assert far["hp"] and far["hq"] and not (far["D"] or far["A"] or far["B"])


TEAM_SLIDES = {"title": "1 TITLE", "fame": "5 FIRST INSTINCT", "result": "10 THE RESULT",
               "rules": "11 SIMPLER RULES", "sure": "13 HOW SURE"}   # comment markers in deck/template.html


def team_code():
    """The team deck's helper functions and the slides we keep, as they stand in deck/template.html."""
    src = (HERE.parent / "template.html").read_text(encoding="utf-8")
    helpers = src[src.index("const fmt=n=>"):src.index("let CUR=1")] + src[src.index("const rv=("):src.index("const S=[];")]
    body = src[src.index("const S=[];"):src.index("/* ---------------------------------------------------------------- engine")]
    parts = re.split(r"\n/\* (\d+ [A-Z][^*]*?) \*/\n", body)
    blocks = dict(zip(parts[1::2], parts[2::2]))
    out = ["const TS={};"]
    for key, marker in TEAM_SLIDES.items():
        found = [b for name, b in blocks.items() if name.startswith(marker)]
        assert len(found) == 1 and found[0].startswith("S.push("), f"deck/template.html: slide '{marker}' not found"
        code = found[0].rstrip()
        assert code.endswith(");")
        out.append(f"TS.{key}=" + code[len("S.push("):-2] + ";")
    return (helpers + "\n".join(out)).replace("${S.length}", "${TOTAL}")


def doc_counts(core):
    pred = pd.read_csv(ROOT / "results" / "predictions.csv")
    p = pred[pred.picked].merge(core[["film_id", "is_doc"]], on="film_id")
    return {a: int(p[p.approach == m].is_doc.sum()) for a, m in (("A", "A_ridge"), ("B", "B_ridge"))}


def clue_effects():
    """Mean effect of every clue on A and on B over the six runs; only the LEARNED ones get a label."""
    coef = pd.read_csv(ROOT / "results" / "coefficients.csv")
    coef = coef[~coef.feature.str.contains("missing")]
    m = coef.groupby(["approach", "feature"]).coef.mean()
    label = dict(charts.LEARNED)
    feats = sorted(set(coef[coef.approach == "A_ridge"].feature))
    return [{"f": label.get(f, f.replace("_", " ")), "lab": f in label, "a": float(m["A_ridge", f]),
             "b": float(m["B_ridge", f])} for f in feats]


def main():
    core = core_films()
    res, facts, f19 = bd.results_facts(), bd.facts(), films19(core)
    check_words(f19)

    def hits(k, h):
        return sum(1 for d in f19 if d[k] and d[h])

    figs, fame_hits = bd.figures(res)
    assert fame_hits == hits("D", "hp")     # the team deck's chart agrees with the list
    data = {"match": facts["match"], "n": facts["n"], "train": facts["train"], "per_year": facts["per_year"],
            "debuts": facts["debuts"], "fame_hits": fame_hits, "res": res, "f19": f19, "docs": doc_counts(core), "clues": clue_effects(),
            "hits": {"D": hits("D", "hp"), "A": hits("A", "hp"), "B": hits("B", "hq")}}
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for token, name in (("%%ARCHIVO%%", "archivo.woff2"), ("%%MONO400%%", "space-mono-400.woff2"),
                        ("%%MONO700%%", "space-mono-700.woff2")):
        html = html.replace(token, base64.b64encode((HERE.parent / "fonts" / name).read_bytes()).decode())
    html = html.replace("/*TEAM*/", team_code())
    html = html.replace("/*FIGS*/", json.dumps(figs, ensure_ascii=False).replace("</", "<\\/"))
    html = html.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    html = html.replace("%%PLOTLYJS%%", get_plotlyjs().replace("</script", "<\\/script"))
    out = HERE / "sundance_animated.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
