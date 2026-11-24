"""Tests for scripts/evaluate.py, on fake predictions (run: python -m pytest tests)."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import evaluate as ev  # noqa: E402
import fake_predictions as fp  # noqa: E402


@pytest.fixture(scope="module")
def films():
    return ev.load_analysis()


@pytest.fixture(scope="module")
def core(films):
    return films[films.in_core]


@pytest.fixture(scope="module")
def fake(films):
    return fp.build(films)


def toy(n=20):
    """Outcome = n, n-1, ..., 1, so every metric can be worked out by hand."""
    return pd.DataFrame({"film_id": [f"f{i:02d}" for i in range(n)],
                         "y": np.arange(n, 0, -1.0),
                         "num_votes": np.arange(n, 0, -1) * 100,
                         "avg_rating": np.linspace(8, 5, n)})


# ------------------------------------------------------------ metrics by hand
def test_metrics_by_hand():
    t = toy()                                     # outcomes 20..1
    picks = t.film_id[5:15]                       # outcomes 15..6
    m = ev.year_metrics(t, picks, "y")
    assert m["mean_outcome"] == 10.5
    assert m["random_mean"] == 10.5
    assert m["oracle_mean"] == 15.5
    assert m["gap_closed"] == 0
    assert m["hit_rate"] == 0.5
    assert m["random_hit_rate"] == 0.5
    assert m["median_votes_picks"] == 1050


def test_perfect_and_worst_rankings():
    t = toy()
    assert ev.year_metrics(t, t.film_id[:10], "y")["gap_closed"] == 1
    assert ev.year_metrics(t, t.film_id[:10], "y")["hit_rate"] == 1
    worst = ev.year_metrics(t, t.film_id[10:], "y")
    assert worst["gap_closed"] == -1 and worst["hit_rate"] == 0


def test_wrong_number_of_picks_fails():
    with pytest.raises(AssertionError):
        ev.year_metrics(toy(), toy().film_id[:9], "y")


# ------------------------------------------------------------ spec 3.7 acceptance checks
@pytest.mark.parametrize("target", list(ev.TARGETS.values()))
def test_random_ranking_averages_to_zero(core, target):
    rng = np.random.default_rng(0)
    for year in ev.TEST_YEARS:
        F = core[core.fest_year == year]
        ms = [ev.year_metrics(F, rng.choice(F.film_id, ev.K, replace=False), target)
              for _ in range(300)]
        # about 4 standard errors: a true mean of 0 passes, a biased metric does not
        assert abs(np.mean([m["gap_closed"] for m in ms])) < 0.06
        assert abs(np.mean([m["hit_rate"] for m in ms]) - ev.K / len(F)) < 0.025


def test_oracle_is_one_on_its_own_outcome_and_reported_on_the_other(fake, core):
    by_year = ev.metrics_by_year(fake[0], core)
    for o in ev.TARGETS:
        own = by_year[(by_year.approach == f"oracle_{o}") & (by_year.outcome == o)]
        assert np.allclose(own.gap_closed, 1) and np.allclose(own.hit_rate, 1)
        other = by_year[(by_year.approach == f"oracle_{o}") & (by_year.outcome != o)]
        assert len(other) == 6 and (other.gap_closed < 1).all()


def test_random_columns_match_candidate_set(fake, core):
    by_year = ev.metrics_by_year(fake[0], core)
    for r in by_year.itertuples():
        F = core[core.fest_year == r.test_year]
        assert r.random_hit_rate == pytest.approx(10 / len(F))
        assert r.random_mean == pytest.approx(F[r.target].mean())


def test_no_tie_at_the_oracle_cut(core):
    """If this ever fails, hit_rate depends on an arbitrary tie-break."""
    for year in ev.TEST_YEARS:
        for y in ev.TARGETS.values():
            v = core[core.fest_year == year][y].sort_values(ascending=False).to_numpy()
            assert v[9] > v[10], (year, y)


# ------------------------------------------------------------ aggregates
def test_baseline_differs_from_itself_by_nothing(fake, core):
    s = ev.summarise(ev.metrics_by_year(fake[0], core))
    b = s[s.approach == "baseline"]
    assert (b[["diff_vs_baseline", "diff_lo90", "diff_hi90", "wins_vs_baseline"]] == 0).to_numpy().all()


def test_bootstrap_reproducible_and_brackets_mean(fake, core):
    by_year = ev.metrics_by_year(fake[0], core)
    a, b = ev.summarise(by_year), ev.summarise(by_year)
    pd.testing.assert_frame_equal(a, b)
    assert ((a.gap_closed_lo90 <= a.gap_closed + 1e-12)
            & (a.gap_closed <= a.gap_closed_hi90 + 1e-12)).all()


def test_bootstrap_interval_matches_direct_calculation():
    v = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    draws = np.random.default_rng(0).integers(0, 6, size=(2000, 6))
    want = np.quantile([v[d].mean() for d in draws], [0.05, 0.95])
    assert np.allclose(ev.interval(v, ev.bootstrap_years(6)), want)


def test_wins_are_strict_and_counted_by_year():
    rows = [{"test_year": y, "approach": a, "outcome": "popularity", "gap_closed": g,
             **{c: 0.0 for c in ev.PER_YEAR if c != "gap_closed"}}
            for y, base, x in [(2017, .1, .2), (2018, .1, .1), (2019, .3, .2), (2020, 0, .5)]
            for a, g in [("baseline", base), ("A_ridge", x)]]
    s = ev.summarise(pd.DataFrame(rows)).set_index("approach")
    assert s.loc["A_ridge", "wins_vs_baseline"] == 2
    assert s.loc["A_ridge", "diff_vs_baseline"] == pytest.approx(0.125)


# ------------------------------------------------------------ contract checks on predictions
@pytest.mark.parametrize("breakage", ["extra_pick", "missing_film", "wrong_year", "dup",
                                      "missing_year", "score_order", "noncore"])
def test_bad_predictions_are_rejected(fake, films, core, breakage):
    p = fake[0].copy()
    a = p.approach == "A_ridge"
    if breakage == "extra_pick":
        p.loc[p[a & (p["rank"] == 11)].index[0], "picked"] = True
    elif breakage == "missing_film":
        p = p.drop(p[a & (p["rank"] == 60)].index[0])
    elif breakage == "wrong_year":
        p.loc[p[a & (p.test_year == 2019)].index[0], "test_year"] = 2020
    elif breakage == "dup":
        p = pd.concat([p, p[a].head(1)])
    elif breakage == "missing_year":
        p = p[~(a & (p.test_year == 2022))]
    elif breakage == "score_order":
        p.loc[a, "score"] = -p.loc[a, "score"]
    elif breakage == "noncore":
        p.loc[p.index[0], "film_id"] = films.loc[
            ~films.in_core & (films.fest_year == 2017), "film_id"].iloc[0]
    with pytest.raises(AssertionError):
        ev.validate_predictions(p, core)


def test_good_predictions_pass(fake, core):
    ev.validate_predictions(fake[0], core)


# ------------------------------------------------------------ explanations
def test_contributions_rebuild_the_score(fake, films):
    pred, coef = fake
    for year in ev.TEST_YEARS:
        for app in ("A_ridge", "B_ridge"):
            c = ev.contributions(coef, films, year, app)
            assert ev.check_contributions(c, pred, year, app) < 1e-9


def test_contributions_notice_a_model_mismatch(fake, films):
    pred, coef = fake
    c = ev.contributions(coef.assign(coef=coef.coef * 2), films, 2019, "A_ridge")
    assert ev.check_contributions(c, pred, 2019, "A_ridge") > 1e-3


def test_shortlists_and_only_in_one_list(fake, core):
    pred, coef = fake
    s = ev.shortlists(pred, core, 2019)
    assert (s.groupby("approach").size() == 10).all() and len(s) == 30
    once = ev.only_in_one_list(pred, core, coef, 2019)
    counts = s.film_id.value_counts()
    assert set(once.film_id) == set(counts[counts == 1].index)
    assert (once.why_A_ridge != "").all()


# ------------------------------------------------------------ whole run
def test_full_run_writes_every_file(tmp_path):
    fp.write(tmp_path)
    ev.run(tmp_path)
    names = ["metrics_by_year.csv", "metrics_summary.csv", "tradeoff.csv", "robustness.csv",
             "tradeoff.png", "gap_closed_by_year.png", "coefficients.png"]
    names += [f"{n}_{y}.csv" for n in ("shortlists", "only_in_one_list") for y in ev.TEST_YEARS]
    assert [n for n in names if not (tmp_path / n).exists()] == []
    rob = pd.read_csv(tmp_path / "robustness.csv")
    assert set(rob.check) == {"main", "R1", "R2", "R3"}
    assert (rob[rob.check == "R1"].n_years == 4).all()


def test_missing_optional_inputs_are_skipped_not_invented(tmp_path, capsys):
    fp.write(tmp_path, with_robustness=False)
    (tmp_path / "coefficients.csv").unlink()
    ev.run(tmp_path)
    out = capsys.readouterr().out
    assert out.count("SKIPPED") == 4
    assert set(pd.read_csv(tmp_path / "robustness.csv").check) == {"main", "R1"}
    assert not (tmp_path / "coefficients.png").exists()
