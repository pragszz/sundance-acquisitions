"""Evaluate the ranked lists in results/predictions.csv against IMDb outcomes.

Implements section 3 of docs/AGENT_SPEC.md. Every approach is scored on BOTH outcomes
(popularity = log_votes_z, quality = shrunk_rating), so the trade-off is visible.

Reads   data/analysis.csv, results/predictions.csv
        results/coefficients.csv                  (optional: explanations, coefficient chart)
        results/predictions_r2.csv                (optional: R2, all sections)
        results/predictions_r3_m250.csv, _m4000   (optional: R3, B retrained on other m)
Writes  results/metrics_by_year.csv, metrics_summary.csv, tradeoff.csv, robustness.csv,
        shortlists_<year>.csv, only_in_one_list_<year>.csv,
        tradeoff.png, gap_closed_by_year.png, coefficients.png

Optional inputs that are missing are reported as SKIPPED, never filled in.
Usage: python scripts/evaluate.py [--results-dir results]
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from columns import FEATURES, TARGET_A, TARGET_B  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "data" / "analysis.csv"

K = 10
TEST_YEARS = [2017, 2018, 2019, 2020, 2021, 2022]
ONLINE_YEARS = [2021, 2022]                       # dropped in R1
SHORTLIST_YEAR = 2019                             # printed; all years are written
N_BOOT, BOOT_SEED, CI = 2000, 0, 0.90
TARGETS = {"popularity": TARGET_A, "quality": TARGET_B}
MAIN = ["baseline", "A_ridge", "B_ridge"]         # shown side by side in the shortlists
R3_VARIANTS = [250, 4000]
PRED_COLS = ["film_id", "test_year", "approach", "score", "rank", "picked"]
PER_YEAR = ["mean_outcome", "random_mean", "oracle_mean", "gap_closed", "hit_rate",
            "random_hit_rate", "median_votes_picks", "mean_rating_picks"]


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------- loading + contract checks
def load_analysis(path=ANALYSIS):
    df = pd.read_csv(path)
    assert df.film_id.is_unique
    return df


def validate_predictions(pred, films):
    """Fail loudly if predictions break the contract in AGENT_SPEC 2.6-2.8.
    `films` = the candidate films (core for the main run, all sections for R2)."""
    missing = set(PRED_COLS) - set(pred.columns)
    assert not missing, f"predictions missing columns {sorted(missing)}"
    assert not pred.duplicated(["film_id", "approach"]).any(), "duplicate (film_id, approach)"
    years = sorted(pred.test_year.unique())
    assert years == TEST_YEARS, f"test years are {years}, expected {TEST_YEARS}"
    fest = films.set_index("film_id").fest_year
    assert pred.film_id.isin(fest.index).all(), "prediction for a film outside the candidate set"
    assert (pred.film_id.map(fest) == pred.test_year).all(), "film ranked in the wrong year"
    for (year, app), g in pred.groupby(["test_year", "approach"]):
        want = set(films.loc[films.fest_year == year, "film_id"])
        assert set(g.film_id) == want, f"{app} {year}: ranks {len(g)} of {len(want)} films"
        assert sorted(g["rank"]) == list(range(1, len(g) + 1)), f"{app} {year}: bad ranks"
        assert g.picked.sum() == K, f"{app} {year}: {g.picked.sum()} picks, expected {K}"
        assert (g.picked == (g["rank"] <= K)).all(), f"{app} {year}: picked != rank <= {K}"
        if app.startswith(("A_", "B_")):          # rules may sort on several keys
            s = g.sort_values("rank").score.to_numpy()
            assert (np.diff(s) <= 1e-9).all(), f"{app} {year}: rank disagrees with score"
    n = pred.groupby("test_year").approach.nunique()
    assert n.nunique() == 1, f"some approaches are missing years: {n.to_dict()}"


def load_predictions(path, films):
    pred = pd.read_csv(path)
    pred["picked"] = pred["picked"].astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False})
    assert pred.picked.notna().all(), f"{path.name}: unreadable picked values"
    pred["picked"] = pred.picked.astype(bool)
    validate_predictions(pred, films)
    return pred


# ---------------------------------------------------------------- 3.1 per-year metrics
def oracle_ids(films, y):
    """Hindsight-best K films by outcome y. Ties at the cut are broken by film_id."""
    return set(films.sort_values([y, "film_id"], ascending=[False, True]).head(K).film_id)


def year_metrics(films, picked_ids, y):
    """All metrics for one (year, approach, outcome). `films` = every candidate that year."""
    picked_ids = set(picked_ids)
    P = films[films.film_id.isin(picked_ids)]
    assert len(P) == len(picked_ids) == K, f"{len(P)} picks found, expected {K}"
    oracle = oracle_ids(films, y)
    O = films[films.film_id.isin(oracle)]
    mean, rand, best = P[y].mean(), films[y].mean(), O[y].mean()
    assert best > rand, "oracle no better than random: gap undefined"
    return {
        "n_films": len(films),
        "mean_outcome": mean,
        "random_mean": rand,
        "oracle_mean": best,
        "gap_closed": (mean - rand) / (best - rand),
        "hit_rate": len(picked_ids & oracle) / K,
        "random_hit_rate": K / len(films),
        "median_votes_picks": P.num_votes.median(),
        "mean_rating_picks": P.avg_rating.mean(),
    }


def metrics_by_year(pred, films, targets=TARGETS):
    rows = []
    for (year, app), g in pred.groupby(["test_year", "approach"]):
        F = films[films.fest_year == year]
        for name, y in targets.items():
            rows.append({"test_year": year, "approach": app, "outcome": name, "target": y,
                         **year_metrics(F, g.loc[g.picked, "film_id"], y)})
    # The oracle of each outcome scored on the other one is reported, not assumed (3.7).
    for year in sorted(pred.test_year.unique()):
        F = films[films.fest_year == year]
        for src, ysrc in targets.items():
            for name, y in targets.items():
                rows.append({"test_year": year, "approach": f"oracle_{src}", "outcome": name,
                             "target": y, **year_metrics(F, oracle_ids(F, ysrc), y)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3.2 aggregates + bootstrap
def bootstrap_years(n_years):
    """The same year resamples for every approach, which makes the comparison paired."""
    return np.random.default_rng(BOOT_SEED).integers(0, n_years, size=(N_BOOT, n_years))


def interval(values, draws):
    means = np.asarray(values, float)[draws].mean(axis=1)
    return np.quantile(means, [(1 - CI) / 2, (1 + CI) / 2])


def summarise(by_year):
    rows = []
    for outcome, g in by_year.groupby("outcome"):
        gap = g.pivot(index="test_year", columns="approach", values="gap_closed").sort_index()
        assert gap.notna().all().all(), "an approach is missing a test year"
        draws = bootstrap_years(len(gap))
        for app, a in g.groupby("approach"):
            diff = gap[app] - gap["baseline"]
            lo, hi = interval(gap[app], draws)
            dlo, dhi = interval(diff, draws)
            rows.append({"approach": app, "outcome": outcome, "n_years": len(gap),
                         **a[PER_YEAR].mean().to_dict(),
                         "gap_closed_lo90": lo, "gap_closed_hi90": hi,
                         "diff_vs_baseline": diff.mean(),
                         "diff_lo90": dlo, "diff_hi90": dhi,
                         "wins_vs_baseline": int((diff > 0).sum())})
    return pd.DataFrame(rows).sort_values(["outcome", "approach"]).reset_index(drop=True)


# ---------------------------------------------------------------- 3.3 trade-off
def tradeoff(summary):
    t = summary.pivot(index="approach", columns="outcome", values="gap_closed")
    t = t.rename(columns={o: f"{o}_gap_closed" for o in t.columns})
    t["mean_of_both"] = t.mean(axis=1)
    order = MAIN + sorted(set(t.index) - set(MAIN))
    return t.loc[[a for a in order if a in t.index]].reset_index()


# ---------------------------------------------------------------- 3.4 shortlists
def shortlists(pred, films, year):
    cols = ["film_id", "title", "section", "is_doc", "dir_debut", "num_votes", "avg_rating"]
    g = pred[(pred.test_year == year) & pred.picked & pred.approach.isin(MAIN)]
    out = g.merge(films[cols], on="film_id", validate="many_to_one")
    for name, y in TARGETS.items():
        best = oracle_ids(films[films.fest_year == year], y)
        out[f"hit_{name}"] = out.film_id.isin(best)
    out["_o"] = out.approach.map(MAIN.index)
    return out.sort_values(["_o", "rank"])[
        ["test_year", "approach", "rank"] + cols + ["hit_popularity", "hit_quality"]]


def contributions(coef, films, year, approach):
    """coef x standardised feature value, per film: how far each feature moved the score.

    Rebuilds the training fold's median / mean / sd (core films, years < T), the same
    preprocessing as AGENT_SPEC 2.2. Missing-value indicators are included when the
    coefficient name contains 'missing' and ends in the feature name.
    """
    c = coef[(coef.test_year == year) & (coef.approach == approach)]
    c = c.set_index("feature").coef
    core = films[films.in_core]
    train, test = core[core.fest_year < year], core[core.fest_year == year]
    out = pd.DataFrame(index=test.film_id)
    unknown = []
    for name, b in c.items():
        base = next((f for f in FEATURES if name == f or name.endswith("__" + f)), None)
        if base is None and "missing" in name:
            base = next((f for f in FEATURES if name.endswith(f)), None)
        if base is None:
            unknown.append(name)
            continue
        if "missing" in name:
            tr, te = train[base].isna().astype(float), test[base].isna().astype(float)
        else:
            med = train[base].median()
            tr, te = train[base].fillna(med), test[base].fillna(med)
        sd = tr.std(ddof=0)
        # A constant column (sd 0) is left unscaled, as StandardScaler does.
        out[name] = (b * (te - tr.mean()) / (sd if sd > 0 else 1.0)).to_numpy()
    if unknown:
        log(f"  WARNING {approach} {year}: coefficients not recognised as features: {unknown}")
    return out


def check_contributions(contrib, pred, year, approach):
    """score - sum(contributions) should be one constant (the intercept). If it is not,
    the explanations do not describe the model that made the picks."""
    s = pred[(pred.test_year == year) & (pred.approach == approach)].set_index("film_id").score
    resid = s - contrib.sum(axis=1).reindex(s.index)
    return float(resid.max() - resid.min())


def describe(row, n=3):
    top = row[row.abs() > 1e-9]
    top = top.reindex(top.abs().sort_values(ascending=False).index).head(n)
    return "; ".join(f"{k} {v:+.2f}" for k, v in top.items())


EXPLAIN_FEATURES = ["dir_max_votes", "cast_max_votes", "dir_n_prior", "dir_mean_rating",
                    "cast_mean_rating", "runtime"]


def only_in_one_list(pred, films, coef, year):
    cols = ["film_id", "title", "section", "is_doc", "dir_debut", "num_votes", "avg_rating"]
    g = pred[(pred.test_year == year) & pred.approach.isin(MAIN)]
    picked = g.pivot(index="film_id", columns="approach", values="picked")[MAIN]
    ranks = g.pivot(index="film_id", columns="approach", values="rank")[MAIN]
    once = picked[picked.sum(axis=1) == 1]
    out = pd.DataFrame({"film_id": once.index, "only_in": once.idxmax(axis=1).to_numpy()})
    out = out.merge(ranks.add_prefix("rank_").reset_index(), on="film_id")
    out = out.merge(films[cols + EXPLAIN_FEATURES], on="film_id", validate="one_to_one")
    for app in ["A_ridge", "B_ridge"]:
        if coef is None:
            out[f"why_{app}"] = ""
            continue
        contrib = contributions(coef, films, year, app)
        spread = check_contributions(contrib, pred, year, app)
        if spread > 1e-3:
            log(f"  WARNING {app} {year}: contributions do not rebuild the score "
                f"(spread {spread:.3g}); explanations left blank")
            out[f"why_{app}"] = ""
            continue
        out[f"why_{app}"] = out.film_id.map(contrib.apply(describe, axis=1))
    out["_o"] = out.only_in.map(MAIN.index)
    out["_r"] = [r[f"rank_{r.only_in}"] for _, r in out.iterrows()]
    out.insert(0, "test_year", year)
    return out.sort_values(["_o", "_r"]).drop(columns=["_o", "_r"])


# ---------------------------------------------------------------- 3.5 robustness
ROB_COLS = ["check", "variant", "approach", "outcome", "n_years", "gap_closed",
            "gap_closed_lo90", "gap_closed_hi90", "hit_rate", "diff_vs_baseline",
            "diff_lo90", "diff_hi90", "wins_vs_baseline", "mean_pick_overlap_with_main"]


def pick_overlap(pred, main):
    """Mean number of the 10 picks shared with the main run, per approach."""
    a = pred[pred.picked].groupby(["test_year", "approach"]).film_id.agg(set)
    b = main[main.picked].groupby(["test_year", "approach"]).film_id.agg(set)
    both = a.index.intersection(b.index)
    n = pd.Series({i: len(a[i] & b[i]) for i in both})
    return n.groupby(level=1).mean()


def robustness(pred, by_year, films, results):
    core = films[films.in_core]
    parts = []

    def add(check, variant, summary, overlap=None):
        s = summary.assign(check=check, variant=variant)
        s["mean_pick_overlap_with_main"] = (
            s.approach.map(overlap) if overlap is not None else np.nan)
        parts.append(s)

    add("main", "core, 6 years", summarise(by_year))
    add("R1", "without 2021-22", summarise(by_year[~by_year.test_year.isin(ONLINE_YEARS)]))

    p = results / "predictions_r2.csv"
    if p.exists():
        r2 = load_predictions(p, films)
        add("R2", "all sections", summarise(metrics_by_year(r2, films)), pick_overlap(r2, pred))
    else:
        log(f"  SKIPPED R2: {p.name} not found (needs a rerun of the models)")

    for m in R3_VARIANTS:
        p = results / f"predictions_r3_m{m}.csv"
        if not p.exists():
            log(f"  SKIPPED R3 m={m}: {p.name} not found (needs a rerun of the models)")
            continue
        r3 = load_predictions(p, core)
        b = [a for a in r3.approach.unique() if a.startswith("B_")]
        assert b, f"{p.name}: no B_* approaches"
        # Baseline, A and the rules do not depend on m: take them from the main run.
        mixed = pd.concat([pred[~pred.approach.isin(b)], r3[r3.approach.isin(b)]])
        t = {"quality": f"{TARGET_B}_m{m}"}
        s = summarise(metrics_by_year(mixed, core, t))
        add("R3", f"m={m}", s, pick_overlap(r3[r3.approach.isin(b)], pred))
    return pd.concat(parts)[ROB_COLS].reset_index(drop=True)


# ---------------------------------------------------------------- charts
INK, INK2, MUTED, GRID, AXIS, SURFACE = ("#0b0b0b", "#52514e", "#898781", "#e1e0d9",
                                         "#c3c2b7", "#fcfcfb")
COLOR = {"baseline": INK2, "A": "#2a78d6", "B": "#eb6834", "rule": MUTED}
LABEL = {"baseline": "Baseline (director fame)", "A_ridge": "A: popularity model",
         "B_ridge": "B: quality model", "A_gbm": "A: boosted trees",
         "B_gbm": "B: boosted trees", "rule_premieres": "Rule: Premieres first",
         "rule_doc_quality": "Rule: best-rated doc directors"}


def color_of(app):
    return COLOR.get(app) or COLOR["rule" if app.startswith("rule") else app[0]]


def new_fig(fake, **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(**kw)
    if fake:
        fig.text(0.5, 0.5, "FAKE DATA", fontsize=64, color="#d03b3b", alpha=0.18,
                 ha="center", va="center", rotation=20, weight="bold", zorder=10)
    return fig, axes


def save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_tradeoff(tr, path, fake=False):
    fig, ax = new_fig(fake, figsize=(8, 6), layout="constrained")
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvline(0, color=AXIS, lw=1)
    for r in tr[~tr.approach.str.startswith("oracle")].itertuples():
        x, y, c = r.popularity_gap_closed, r.quality_gap_closed, color_of(r.approach)
        solid = r.approach in MAIN
        ax.scatter(x, y, s=110 if solid else 70, zorder=3, linewidths=2,
                   facecolor=c if solid else SURFACE, edgecolor=SURFACE if solid else c)
        ax.annotate(LABEL.get(r.approach, r.approach), (x, y), xytext=(9, 5),
                    textcoords="offset points", fontsize=10, color=INK if solid else INK2)
    ax.margins(x=0.28, y=0.18)
    ax.set_xlabel("Popularity: share of the gap to perfect closed (0 = random, 1 = perfect)")
    ax.set_ylabel("Quality: share of the gap to perfect closed")
    ax.set_title("Trade-off: popularity vs. quality of the 10 picks, mean of 6 test years",
                 loc="left")
    save(fig, path)


def plot_by_year(by_year, path, fake=False):
    fig, axes = new_fig(fake, ncols=2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, outcome in zip(axes, TARGETS):
        g = by_year[by_year.outcome == outcome]
        ax.axhline(0, color=AXIS, lw=1)
        for app in MAIN:
            s = g[g.approach == app].sort_values("test_year")
            ax.plot(s.test_year, s.gap_closed, color=color_of(app), lw=2, marker="o", ms=7,
                    mec=SURFACE, mew=1.5, solid_capstyle="round", label=LABEL[app])
        ax.axvspan(2020.5, 2022.5, color=GRID, alpha=0.45, lw=0, zorder=0)
        ax.text(2021.5, 0.98, "online editions", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=INK2)
        ax.set_xlim(2016.5, 2022.5)
        ax.set_xticks(TEST_YEARS)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Scored on {outcome}", loc="left")
    axes[0].set_ylabel("Gap to perfect closed (0 = random)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3,
               frameon=False)
    save(fig, path)


def plot_coefficients(coef, path, fake=False, n=12):
    """Ridge coefficients averaged over folds; whiskers = min to max across folds."""
    fig, axes = new_fig(fake, ncols=2, figsize=(11, 5.2), layout="constrained")
    for ax, app in zip(axes, ["A_ridge", "B_ridge"]):
        g = coef[coef.approach == app].groupby("feature").coef.agg(["mean", "min", "max"])
        g = g.reindex(g["mean"].abs().sort_values(ascending=False).index).head(n)[::-1]
        ax.axvline(0, color=AXIS, lw=1)
        ax.hlines(range(len(g)), g["min"], g["max"], color=color_of(app), lw=2, alpha=0.4)
        ax.scatter(g["mean"], range(len(g)), color=color_of(app), s=60, edgecolor=SURFACE,
                   linewidths=1.5, zorder=3)
        ax.set_yticks(range(len(g)), g.index)
        ax.tick_params(axis="y", colors=INK2, length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(LABEL[app], loc="left")
        ax.set_xlabel("Effect of +1 SD on the prediction")
    fig.supxlabel("Dot = mean over the 6 folds, line = range over folds", fontsize=9,
                  color=INK2)
    save(fig, path)


# ---------------------------------------------------------------- run
def run(results):
    results = pathlib.Path(results)
    fake = (results / "FAKE").exists()
    if fake:
        log("*** FAKE PREDICTIONS: numbers below mean nothing ***")
    films = load_analysis()
    core = films[films.in_core]
    pred = load_predictions(results / "predictions.csv", core)
    cpath = results / "coefficients.csv"
    coef = pd.read_csv(cpath) if cpath.exists() else None
    if coef is None:
        log("  SKIPPED coefficient chart and explanations: coefficients.csv not found")

    by_year = metrics_by_year(pred, core)
    summary = summarise(by_year)
    tr = tradeoff(summary)
    rob = robustness(pred, by_year, films, results)
    by_year.to_csv(results / "metrics_by_year.csv", index=False)
    summary.to_csv(results / "metrics_summary.csv", index=False)
    tr.to_csv(results / "tradeoff.csv", index=False)
    rob.to_csv(results / "robustness.csv", index=False)
    for year in TEST_YEARS:
        shortlists(pred, core, year).to_csv(results / f"shortlists_{year}.csv", index=False)
        only_in_one_list(pred, core, coef, year).to_csv(
            results / f"only_in_one_list_{year}.csv", index=False)
    plot_tradeoff(tr, results / "tradeoff.png", fake)
    plot_by_year(by_year, results / "gap_closed_by_year.png", fake)
    if coef is not None:
        plot_coefficients(coef, results / "coefficients.png", fake)

    log("\nTrade-off (mean gap closed over test years):")
    log(tr.round(3).to_string(index=False))
    log("\nDifference vs. baseline, 90% bootstrap interval (6 years: a small sample):")
    log(summary[["approach", "outcome", "gap_closed", "diff_vs_baseline", "diff_lo90",
                 "diff_hi90", "wins_vs_baseline"]].round(3).to_string(index=False))
    log(f"\nShortlists {SHORTLIST_YEAR}:")
    log(shortlists(pred, core, SHORTLIST_YEAR)[
        ["approach", "rank", "title", "section", "num_votes", "avg_rating"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    run(ap.parse_args().results_dir)


if __name__ == "__main__":
    main()
