"""Build deck/sundance.html: one offline file (data and fonts embedded) from data/analysis.csv.

Every number on the slides is computed here, so the deck cannot drift from the data.
Usage: python deck/build_deck.py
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


def main():
    data = json.dumps(facts(), ensure_ascii=False).replace("</", "<\\/")
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for token, name in (("%%MARCELLUS%%", "marcellus.woff2"), ("%%HANKEN%%", "hanken-grotesk.woff2")):
        html = html.replace(token, base64.b64encode((HERE / "fonts" / name).read_bytes()).decode())
    out = HERE / "sundance.html"
    out.write_text(html.replace("/*DATA*/", data), encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
