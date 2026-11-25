"""Build deck/sundance.html: one offline file (data and fonts embedded) from data/analysis.csv
and results/ (run scripts/run_models.py and scripts/evaluate.py first).

Every number on the slides is computed here, so the deck cannot drift from the data.
Slides and design: deck/template.html. Charts: deck/charts.py (Plotly, embedded so the deck works
offline). Fonts (SIL Open Font License): Archivo, Space Mono.
Usage: python deck/build_deck.py      then open deck/sundance.html (arrows / click; N = notes, F = full screen)
PDF:   open deck/sundance.html?print in Chrome and print, or use headless Chrome --print-to-pdf.
"""
import base64
import json
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402

N_PAIRS = 4000


def contours(x, y, xr, yr, bw, levels):
    """Density contours of points, as paths in 0-1 plot coordinates."""
    X, Y = np.meshgrid(np.linspace(*xr, 90), np.linspace(*yr, 70))
    Z = sum(np.exp(-.5 * (((X - a) / bw[0]) ** 2 + ((Y - b) / bw[1]) ** 2)) for a, b in zip(x, y))
    Z = Z / Z.max()
    top = np.unravel_index(Z.argmax(), Z.shape)
    cs = plt.contour(X, Y, Z, levels=levels)
    paths = [[k, [[round(float((p[0] - xr[0]) / (xr[1] - xr[0])), 4),
                   round(float((p[1] - yr[0]) / (yr[1] - yr[0])), 4)] for p in seg]]
             for k, segs in enumerate(cs.allsegs) for seg in segs if len(seg) > 8]
    plt.close()
    peak = [float((X[top] - xr[0]) / (xr[1] - xr[0])), float((Y[top] - yr[0]) / (yr[1] - yr[0]))]
    return {"paths": paths, "peak": peak}


def noise(core, target):
    """Difference in mean gap closed between two random lists, N_PAIRS times."""
    rng = np.random.default_rng(1)
    draws = ev.bootstrap_years(len(ev.TEST_YEARS))
    diffs = []
    for year in ev.TEST_YEARS:
        v = core[core.fest_year == year][target].to_numpy()
        best = np.sort(v)[-ev.K:].mean()

        def gaps():
            return np.array([(v[rng.choice(len(v), ev.K, replace=False)].mean() - v.mean())
                             / (best - v.mean()) for _ in range(N_PAIRS)])
        diffs.append(gaps() - gaps())
    diffs = np.array(diffs).T
    lo, hi = np.array([ev.interval(d, draws) for d in diffs]).T
    return diffs.mean(axis=1), float(((lo > 0) | (hi < 0)).mean())


def facts():
    films = ev.load_analysis()
    core = films[films.in_core].copy()
    match = pd.read_csv(ROOT / "data" / "film_imdb_match.csv")
    years = {}
    for y, g in core.groupby("fest_year"):
        g = g.sort_values("num_votes", ascending=False)
        years[int(y)] = {"v": [int(v) for v in g.num_votes],
                         "debut": [int(d) for d in g.dir_debut.head(10)],
                         "share": float(g.num_votes.head(10).sum() / g.num_votes.sum())}
    e = core[core.fest_year == 2018].sort_values(["dir_max_votes", "cast_max_votes"],
                                                 ascending=False).reset_index(drop=True)
    e["fame"] = e.index + 1
    e["vr"] = e.num_votes.rank(ascending=False).astype(int)
    f18 = [{"t": r.title, "s": r.section, "v": int(r.num_votes), "f": int(r.fame), "vr": int(r.vr)}
           for r in e.itertuples()]
    lv = np.log10(core.num_votes)
    kinds = {}
    for name, d in (("doc", 1), ("fic", 0)):
        k = core[core.is_doc == d]
        kinds[name] = {"n": len(k), "median": int(k.num_votes.median()),
                       "rating": float(k.avg_rating.mean()),
                       "r": float(np.corrcoef(np.log1p(k.num_votes), k.avg_rating)[0, 1]),
                       **contours(lv[k.index], k.avg_rating, (1, 6.1), (3, 9.3), (.28, .3),
                                  [.15, .35, .55, .75, .92])}
    diff, rate_p = noise(core, ev.TARGET_A)
    _, rate_q = noise(core, ev.TARGET_B)
    h, edges = np.histogram(diff, bins=41, range=(-.42, .42))
    over = []
    for y in ev.TEST_YEARS:
        g = core[core.fest_year == y]
        over.append(len(ev.oracle_ids(g, ev.TARGET_A) & ev.oracle_ids(g, ev.TARGET_B)))
    test = core[core.fest_year.isin(ev.TEST_YEARS)]
    # "twenty-four of the sixty" is spelled out in a title: fail if the data changes
    assert sum(sum(years[y]["debut"]) for y in ev.TEST_YEARS) == 24
    assert len(match) == 841 and len(films) == 836 and len(core) == 706
    return {
        "y18": f18, "years": years, "kinds": kinds,
        "r_all": float(np.corrcoef(np.log1p(core.num_votes), core.avg_rating)[0, 1]),
        "n": {"listed": len(match), "usable": len(films), "core": len(core), "test": len(test)},
        "match": {k: int(v) for k, v in match.match_method.value_counts().items()},
        "train": [int((core.fest_year < y).sum()) for y in ev.TEST_YEARS],
        "per_year": [int((core.fest_year == y).sum()) for y in sorted(core.fest_year.unique())],
        "debuts": sum(sum(years[y]["debut"]) for y in ev.TEST_YEARS),
        "debut_share": float(core.dir_debut.mean()),
        "noise": {"h": [int(v) for v in h], "lo": float(edges[0]), "hi": float(edges[-1]),
                  "pop": rate_p, "qual": rate_q},
        "overlap": [min(over), max(over)],
    }


SHOWCASE_YEAR = 2019   # fixed in docs/AGENT_SPEC.md before any results existed
PLAIN = {   # model features in plain words, for the "what each model learned" slide
    "cast_mean_log_votes": "Cast’s typical earlier votes", "cast_log_max_votes": "Cast’s best-known film",
    "cast_max_n_prior": "Cast’s number of earlier films", "cast_n": "Billed actors found",
    "dir_mean_log_votes": "Director’s typical earlier votes", "dir_log_max_votes": "Director’s best-known film",
    "dir_debut": "First feature film", "dir_n_prior": "Director’s earlier films",
    "dir_mean_rating": "Director’s earlier ratings", "dir_n_prior_shorts": "Director’s earlier shorts",
    "runtime": "Longer runtime", "is_doc": "Documentary", "sec_midnight": "Midnight section",
    "sec_premieres": "Premieres section", "genre_horror": "Horror", "genre_music": "Music",
    "genre_drama": "Drama", "genre_comedy": "Comedy", "genre_mystery": "Mystery", "genre_crime": "Crime",
    "world_section": "World section", "has_cast": "Has billed cast", "cast_mean_rating": "Cast’s earlier ratings",
}


def split_picks(pred, year, n_a):
    """Top n_a films of A's ranking, then fill to K from B's ranking (no duplicates)."""
    g = pred[pred.test_year == year]
    a = g[g.approach == "A_ridge"].sort_values("rank").film_id.tolist()
    b = g[g.approach == "B_ridge"].sort_values("rank").film_id.tolist()
    out = a[:n_a]
    out += [f for f in b if f not in out][:ev.K - n_a]
    return out


def results_facts():
    """Every results number on the slides, read from results/ (run run_models.py, evaluate.py first)."""
    R = ROOT / "results"
    films = ev.load_analysis()
    core = films[films.in_core]
    pred = pd.read_csv(R / "predictions.csv")
    by_year = pd.read_csv(R / "metrics_by_year.csv")
    summ = pd.read_csv(R / "metrics_summary.csv")
    rob = pd.read_csv(R / "robustness.csv")
    coef = pd.read_csv(R / "coefficients.csv")

    gap = {o: by_year[by_year.outcome == o].pivot(index="test_year", columns="approach",
                                                   values="gap_closed") for o in ev.TARGETS}
    mean = {o: {a: float(v) for a, v in gap[o].mean().items()} for o in gap}
    wins = lambda o, a, b: int((gap[o][a] > gap[o][b]).sum())
    s = summ.set_index(["approach", "outcome"])
    hit = {f"{a}|{o}": float(s.loc[(a, o), "hit_rate"]) for a, o in s.index}
    rand_hit = float(summ.random_hit_rate.mean())

    # titles state these in words: fail if the results change
    assert wins("popularity", "A_ridge", "baseline") == 6 and wins("quality", "B_ridge", "baseline") == 6
    assert wins("popularity", "A_ridge", "rule_premieres") == 6
    assert wins("quality", "B_ridge", "rule_doc_quality") <= 3

    # shortlists for the showcase year
    cols = ["film_id", "title", "section", "is_doc", "dir_debut", "num_votes", "avg_rating"]
    F = core[core.fest_year == SHOWCASE_YEAR]
    best = {o: ev.oracle_ids(F, t) for o, t in ev.TARGETS.items()}
    lists = {}
    for app in ["baseline", "A_ridge", "B_ridge"]:
        g = pred[(pred.test_year == SHOWCASE_YEAR) & (pred.approach == app) & pred.picked]
        g = g.merge(F[cols], on="film_id").sort_values("rank")
        lists[app] = [{"t": r.title, "s": r.section, "doc": int(r.is_doc), "deb": int(r.dir_debut),
                       "v": int(r.num_votes), "r": float(r.avg_rating),
                       "hp": r.film_id in best["popularity"], "hq": r.film_id in best["quality"]}
                      for r in g.itertuples()]
    picked = {a: {d["t"] for d in v} for a, v in lists.items()}
    oracle = {o: F[F.film_id.isin(best[o])].sort_values(t, ascending=False).title.tolist()
              for o, t in ev.TARGETS.items()}

    # overlap between lists, mean over test years
    def shared(a, b):
        n = []
        for y in ev.TEST_YEARS:
            g = pred[(pred.test_year == y) & pred.picked]
            n.append(len(set(g[g.approach == a].film_id) & set(g[g.approach == b].film_id)))
        return n

    # what each ridge model learned: mean standardised coefficient over the six folds
    learned = {}
    for app in ["A_ridge", "B_ridge"]:
        g = coef[(coef.approach == app) & ~coef.feature.str.contains("missing")]
        g = g.groupby("feature").coef.mean()
        g = g.reindex(g.abs().sort_values(ascending=False).index).head(6)
        learned[app] = [{"f": PLAIN.get(f, f), "c": float(c)} for f, c in g.items()]

    # robustness rows (gap closed)
    def rv(check, variant, app, outcome):
        q = rob[(rob.check == check) & (rob.variant == variant) & (rob.approach == app)
                & (rob.outcome == outcome)]
        assert len(q) <= 1
        return float(q.gap_closed.iloc[0]) if len(q) else None
    robust = [{"name": n, "v": v, "A": rv(c, v, "A_ridge", "popularity"), "B": rv(c, v, "B_ridge", "quality"),
               "base": rv(c, v, "baseline", "popularity"), "baseq": rv(c, v, "baseline", "quality")}
              for c, v, n in [("main", "core, 6 years", "Main result, six test years"),
                              ("R1", "without 2021-22", "In-person years only (no 2021–22)"),
                              ("R2", "all sections", "All sections (adds NEXT, Doc Premieres)"),
                              ("R3", "m=250", "Weaker rating adjustment (m = 250)"),
                              ("R3", "m=4000", "Stronger rating adjustment (m = 4,000)")]]
    for row in robust:   # every variant keeps each model ahead of director fame on its own goal
        if row["A"] is not None:
            assert row["A"] > row["base"]
        assert row["B"] > row["baseq"]

    # the buy-decision dial: n bids from A, the rest from B, all 11 splits
    dial = []
    for n_a in range(ev.K, -1, -1):
        m = {o: np.mean([ev.year_metrics(core[core.fest_year == y], split_picks(pred, y, n_a), t)
                         ["gap_closed"] for y in ev.TEST_YEARS]) for o, t in ev.TARGETS.items()}
        dial.append({"a": n_a, "p": float(m["popularity"]), "q": float(m["quality"])})
    d73 = next(d for d in dial if d["a"] == 7)
    assert d73["p"] > mean["popularity"]["baseline"] and d73["q"] > mean["quality"]["baseline"]

    # shrinkage example for the outcome definition
    lo = core[core.num_votes < 50].sort_values("avg_rating", ascending=False).iloc[0]
    picks = pred[pred.picked].merge(core[["film_id", "is_doc"]], on="film_id")
    doc_share = {a: float(v) for a, v in picks.groupby("approach").is_doc.mean().items()}

    # extra one-line rules, scored exactly like the main results (fixed random tie-break)
    tie = pd.Series(np.random.RandomState(0).rand(len(core)), index=core.index)
    extra_rules = {"cast_fame": ["cast_max_votes", "dir_max_votes"], "runtime": ["runtime"]}
    extra = {}
    for name, keys in extra_rules.items():
        gp, gq, beat = [], [], 0
        for y in ev.TEST_YEARS:
            F = core[core.fest_year == y].assign(_t=tie)
            ids = F.sort_values(keys + ["_t"], ascending=[False] * len(keys) + [True]).head(ev.K).film_id
            gp.append(ev.year_metrics(F, ids, ev.TARGET_A)["gap_closed"])
            gq.append(ev.year_metrics(F, ids, ev.TARGET_B)["gap_closed"])
            beat += int(gap["popularity"].loc[y, "A_ridge"] > gp[-1])
        extra[name] = {"p": float(np.mean(gp)), "q": float(np.mean(gq)), "A_wins": beat}
    assert extra["cast_fame"]["p"] < mean["popularity"]["A_ridge"]

    # one concrete film for the "clues vs outcomes" slide
    F19 = core[core.fest_year == SHOWCASE_YEAR]
    ex = F19[F19.title == "The Farewell"].iloc[0]
    pc_ = pd.read_csv(ROOT / "data" / "prior_credits.csv")
    mine = pc_[(pc_.film_id == ex.film_id) & (pc_.titleType == "movie")]
    cast_best = mine[mine.role == "cast"].sort_values("votes", ascending=False).iloc[0]
    dir_best = mine[mine.role == "director"].sort_values("votes", ascending=False).iloc[0]
    example = {"t": ex.title, "section": ex.section, "runtime": int(ex.runtime),
               "dir_n": int(ex.dir_n_prior), "dir_votes": int(ex.dir_max_votes), "dir_film": dir_best.prior_title,
               "cast_votes": int(ex.cast_max_votes), "cast_film": cast_best.prior_title, "cast_name": cast_best.primaryName,
               "votes": int(ex.num_votes), "rating": float(ex.avg_rating),
               "vote_rank": int((F19.num_votes > ex.num_votes).sum() + 1), "n": len(F19)}
    tuned = pd.read_csv(R / "tuning.csv")
    alpha19 = json.loads(tuned[(tuned.test_year == SHOWCASE_YEAR) & (tuned.approach == "A_ridge")].chosen_params.iloc[0])["alpha"]
    return {
        "example": example, "alpha19": alpha19,
        "doc_share": doc_share, "extra": extra,
        "mean": mean, "hit": hit, "rand_hit": rand_hit,
        "years": {o: {a: [float(gap[o].loc[y, a]) for y in ev.TEST_YEARS]
                      for a in ["baseline", "A_ridge", "B_ridge"]} for o in gap},
        "wins": {"A_base": wins("popularity", "A_ridge", "baseline"),
                 "B_base": wins("quality", "B_ridge", "baseline"),
                 "A_prem": wins("popularity", "A_ridge", "rule_premieres"),
                 "B_doc": wins("quality", "B_ridge", "rule_doc_quality"),
                 "A_gbm": wins("popularity", "A_ridge", "A_gbm"),
                 "B_gbm": wins("quality", "B_ridge", "B_gbm")},
        "show": {"year": SHOWCASE_YEAR, "n": len(F), "lists": lists, "oracle": oracle,
                 "only": {a: sorted(picked[a] - set().union(*(picked[b] for b in picked if b != a)))
                          for a in picked}},
        "shared": {"AB": shared("A_ridge", "B_ridge"), "Abase": shared("A_ridge", "baseline")},
        "learned": learned, "robust": robust, "dial": dial,
        "shrink": {"t": lo.title, "v": int(lo.num_votes), "r": float(lo.avg_rating),
                   "s": float(lo.shrunk_rating)},
        "rating_C": float(core.avg_rating.mean()),
    }


def figures(res):
    """Plotly figures (deck/charts.py), each proving one slide's headline."""
    import charts
    films = ev.load_analysis()
    core = films[films.in_core]
    coef = pd.read_csv(ROOT / "results" / "coefficients.csv")
    fame, hits = charts.fame(core, SHOWCASE_YEAR)   # each figure is {"states": [...]} (see charts.py)
    figs = {"fame": fame, "learned": charts.learned(coef), "years": charts.years(res, ev.TEST_YEARS),
            "rules": charts.rules(res), "mix": charts.mix(res)}
    return figs, hits


def main():
    from plotly.offline import get_plotlyjs
    res = results_facts()
    figs, fame_hits = figures(res)
    assert fame_hits == sum(d["hp"] for d in res["show"]["lists"]["baseline"])  # chart agrees with the list
    data = json.dumps({**facts(), "res": res, "fame_hits": fame_hits}, ensure_ascii=False).replace("</", "<\\/")
    figjson = json.dumps(figs, ensure_ascii=False).replace("</", "<\\/")
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for token, name in (("%%ARCHIVO%%", "archivo.woff2"), ("%%MONO400%%", "space-mono-400.woff2"),
                        ("%%MONO700%%", "space-mono-700.woff2")):
        html = html.replace(token, base64.b64encode((HERE / "fonts" / name).read_bytes()).decode())
    html = html.replace("/*DATA*/", data).replace("/*FIGS*/", figjson)
    html = html.replace("%%PLOTLYJS%%", get_plotlyjs().replace("</script", "<\\/script"))
    out = HERE / "sundance.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
