# Agent spec: training and evaluation

Instructions for anyone (human or Claude Code) writing `scripts/run_models.py` (training) and
`scripts/evaluate.py` (evaluation). Follow this exactly; if something here seems wrong, raise it
instead of working around it. Background: `docs/PROJECT_PLAN.md`, `docs/data_model.md`.

## 0. The decision being simulated

Each January a streaming service's acquisitions team sees the films premiering at Sundance and can
bid seriously on **K = 10**. For every festival year we produce a ranked list of that year's films
and take the top 10. We compare three ways of ranking:

| Approach | What it ranks by | Trained? |
|---|---|---|
| `baseline` | director's best prior IMDb vote count (`dir_max_votes`) | no |
| A: popularity | model prediction of `log_votes_z` | yes |
| B: quality | model prediction of `shrunk_rating` | yes |

It is **supervised regression used for ranking**: fit a regressor on past festivals, predict this
year's films, sort by prediction, take the top 10. Evaluation is on the top 10, not on R².

---

## 1. Input data contract

**Only input:** `data/analysis.csv` (built by `scripts/build_analysis.py`). Do not modify it,
re-derive features, or read raw IMDb files.

**Column lists:** always import from `scripts/columns.py`; never retype column names.

```python
import sys; sys.path.insert(0, "scripts")
from columns import FEATURES, NULLABLE_FEATURES, TARGET_A, TARGET_B, OUTCOMES, \
                    BASELINE_SCORE, BASELINE_TIEBREAK
```

| Group | Columns | Notes |
|---|---|---|
| IDs / filters | `film_id`, `tconst`, `fest_year`, `section`, `in_core`, `title`, `imdb_title` | not model inputs |
| Features | `FEATURES` (35 columns) | all knowable in January of `fest_year` |
| Raw helpers | `dir_max_votes`, `cast_max_votes` | for the baseline and for explaining shortlists; **not** model inputs (their log versions are in `FEATURES`) |
| Outcomes | `OUTCOMES` | IMDb today. **Never model inputs** |

**Row = one film at one festival.** 836 rows; 706 with `in_core == True`.

**Main analysis uses `in_core == True` rows only** (US Dramatic, US Documentary, World Dramatic,
World Documentary, Premieres, Midnight: the sections Wikipedia lists every year). Non-core rows
(NEXT, Doc Premieres) are used only in robustness check R2.

**Missing values:** only `dir_mean_rating` (debut directors / no rated prior films) and
`cast_mean_rating` (no cast / no rated prior films) can be NaN. Everything else is complete;
zero means "none" (e.g. `dir_log_max_votes = 0` for a debut).

### Targets

| Name | Definition | Why |
|---|---|---|
| `log_votes_z` (A) | `log1p(num_votes)`, z-scored **within `fest_year`** using that year's core films | older films have had longer to collect votes; z-scoring per year removes that |
| `shrunk_rating` (B) | `(v·R + m·C) / (v + m)`, v = votes, R = rating, C = 6.629 (mean rating of core films), m = 1000 | ratings from few votes are noise; shrink them toward the mean |
| `shrunk_rating_m250`, `_m4000` | same, m = 250 / 4000 | sensitivity check R3 only |

The within-year z-score and C are part of the **definition of the outcome**, not features, so
computing them on all years is not a leak. Rankings inside a year are unaffected by the z-score.

---

## 2. Training spec (`scripts/run_models.py`)

### 2.1 Walk-forward folds

```
TEST_YEARS = [2017, 2018, 2019, 2020, 2021, 2022]
for T in TEST_YEARS:
    train = df[(df.fest_year <  T) & df.in_core]
    test  = df[(df.fest_year == T) & df.in_core]
```

The first fold trains on 2014–2016 (~247 films); the last on 2014–2021 (~642). Nothing from year
≥ T may touch the fit, the preprocessing, or the hyperparameter choice for fold T.

### 2.2 Preprocessing (fit inside each fold, on `train` only)

Use one sklearn `Pipeline` per model, so every step is fit on training rows only:

- **Drop columns that are constant in `train`** (e.g. `sec_next`, `sec_doc_premieres` in core runs).
- **Ridge:** `SimpleImputer(strategy="median", add_indicator=True)` on `NULLABLE_FEATURES` →
  `StandardScaler` on all features → `Ridge`.
- **Gradient boosting:** `HistGradientBoostingRegressor` takes NaN directly; no scaling.
- Never impute or scale using the full dataset.

### 2.3 Models

| Approach id | Model | Target | Hyperparameter grid |
|---|---|---|---|
| `A_ridge` | Ridge | `TARGET_A` | `alpha ∈ {0.1, 1, 3, 10, 30, 100, 300}` |
| `B_ridge` | Ridge | `TARGET_B` | same |
| `A_gbm` | HistGradientBoostingRegressor | `TARGET_A` | `max_depth ∈ {2, 3}`, `learning_rate ∈ {0.03, 0.1}`, `max_iter ∈ {100, 300}`, `min_samples_leaf = 20` |
| `B_gbm` | same | `TARGET_B` | same |

Ridge is the primary model; GBM is the "does a flexible model add anything?" check. `random_state = 0` everywhere.

### 2.4 Hyperparameter tuning: inside the fold only

For fold T: inner-train = years < T−1, inner-validation = year T−1 (core films). Choose the setting
with the lowest validation MSE, then **refit on all years < T** with that setting. Record the chosen
setting per fold. (MSE keeps the choice stable; one validation year is too noisy for top-10 metrics.)

### 2.5 Non-trained rankings

| Approach id | Score (higher = better) |
|---|---|
| `baseline` | sort by `dir_max_votes` desc, then `cast_max_votes` desc, then a fixed random order (`numpy` seed 0) |
| `rule_premieres` | Premieres films first (by `dir_max_votes`), then all others by `dir_max_votes` |
| `rule_doc_quality` | documentaries first, ordered by `dir_mean_rating` (NaN last), then the rest by `dir_mean_rating` |

These answer the brief's question "could a simple rule achieve much of your result?".

### 2.6 Picks

Within each (test year, approach): `rank` 1 = best score, ties broken as in the baseline;
`picked = rank <= 10`. Exactly 10 picks per (year, approach).

### 2.7 Outputs (in `results/`)

| File | Columns |
|---|---|
| `predictions.csv` | `film_id, test_year, approach, score, rank, picked` (every core film of every test year, for every approach) |
| `coefficients.csv` | `test_year, approach, feature, coef` (Ridge only; coefficients on standardised features) |
| `tuning.csv` | `test_year, approach, chosen_params, val_mse` |

### 2.8 Training acceptance checks (assert in code)

- For every fold: `train.fest_year.max() < T` and `set(train.film_id) ∩ set(test.film_id) == ∅`.
- No column in `OUTCOMES`, `dir_max_votes` or `cast_max_votes` is in the model's input matrix.
- `predictions.groupby(["test_year","approach"]).picked.sum() == 10` for all groups.
- Each approach has a prediction for every core film of every test year.

---

## 3. Evaluation spec (`scripts/evaluate.py`)

Inputs: `results/predictions.csv` + outcomes from `data/analysis.csv`. Evaluate every approach on
**both** outcomes, `y ∈ {log_votes_z, shrunk_rating}`, so the trade-off is visible.

### 3.1 Per (test year T, approach, outcome y)

Let `F_T` = core films of year T (N ≈ 60–86), `P` = the 10 picked films, `O` = the hindsight-best
10 films of `F_T` by `y` (the oracle).

| Metric | Formula | Reads as |
|---|---|---|
| `mean_outcome` | mean of y over P | how good the picks were |
| `random_mean` | mean of y over `F_T` | expected value of 10 random picks (exact, no simulation) |
| `oracle_mean` | mean of y over O | best possible |
| `gap_closed` | `(mean_outcome − random_mean) / (oracle_mean − random_mean)` | 0 = random, 1 = perfect |
| `hit_rate` | `|P ∩ O| / 10` | share of picks truly in the top 10 |
| `random_hit_rate` | `10 / N` | expected hit rate of random picks (~0.12–0.17) |
| `median_votes_picks` | median `num_votes` over P | plain-language popularity |
| `mean_rating_picks` | mean `avg_rating` over P | plain-language quality |

### 3.2 Aggregates across test years

- Mean of each metric over the 6 test years.
- `wins_vs_baseline`: number of test years where the approach's `gap_closed` > the baseline's (out of 6).
- Uncertainty: paired bootstrap over test years (resample the 6 years with replacement, 2,000
  draws, seed 0) for the mean `gap_closed` and for the difference vs. baseline; report 90% intervals.
  Say in the slides that 6 years is a small sample; the per-year table matters as much as the mean.

### 3.3 Trade-off table (the key result)

Rows = approaches; columns = mean `gap_closed` on popularity and on quality.
Expected pattern: A high on popularity / lower on quality; B the reverse; baseline somewhere in
between. Report what actually happens, not the expected pattern.

### 3.4 Shortlists

For one test year (default **2019**; also produce all years): the 10 titles picked by `baseline`,
`A_ridge` and `B_ridge`, with section, `is_doc`, `dir_debut`, `num_votes`, `avg_rating`. List films
that appear in only one list, and explain each with its feature values and the ridge
coefficients (`coefficients.csv`). Write `results/shortlists_<year>.csv` and
`results/only_in_one_list_<year>.csv`.

### 3.5 Robustness checks

| Id | Change | Question |
|---|---|---|
| R1 | drop test years 2021 and 2022 (online festivals) from the aggregates | do conclusions hold on in-person years only? |
| R2 | rerun training + evaluation with `in_core` ignored (adds NEXT, Doc Premieres) | does the section choice change results? |
| R3 | retrain B on `shrunk_rating_m250` and `shrunk_rating_m4000`, evaluate on the same | does the shrinkage strength change B's picks? |

### 3.6 Outputs (in `results/`)

`metrics_by_year.csv`, `metrics_summary.csv` (with bootstrap intervals), `tradeoff.csv`,
`robustness.csv`, shortlist files above, and charts: `tradeoff.png` (x = popularity gap closed,
y = quality gap closed, one point per approach) and `gap_closed_by_year.png`.

### 3.7 Evaluation acceptance checks

- `random_hit_rate` and `random_mean` are computed from the same `F_T` used for picks.
- `gap_closed` for a perfect ranking = 1, for the oracle on the other outcome is reported, not assumed.
- Sanity test: a random ranking evaluated over many seeds averages `gap_closed ≈ 0` and
  `hit_rate ≈ 10/N`.

---

## 4. Rules that must never be broken

1. No outcome column (`OUTCOMES`) as a model input, and no feature derived from one.
2. Nothing from year ≥ T (rows, statistics, tuning) used in fold T.
3. K = 10 always; picks only from that year's films.
4. Main results on `in_core` films; other sections only in R2.
5. Do not drop or filter films based on outcomes (no "remove films with few votes").
6. Do not edit `data/analysis.csv`; if a feature is wrong, fix `scripts/build_analysis.py` and rebuild.
7. Fixed seeds; the whole run must be reproducible with one command.

## 5. Known data caveats (for interpreting results, not for fixing in code)

- Prior-film votes are **today's** votes, not January's: a director's earlier film may have gained
  votes because of this Sundance film. Same for training labels: they are today's outcomes.
- "Top-3 cast" = first three actor/actress entries in IMDb's `title.principals` order. This is close
  to billing order, but IMDb sometimes omits a known actor (e.g. Tzi Ma is not listed for *The Farewell*).
  Cast credits are counted only where the actor is a listed principal of the earlier film.
- 2021 and 2022 were online festivals with fewer films (59, 64 core vs. ~83).
- Votes measure IMDb engagement, not streaming views; outcomes partly reflect distribution and marketing.
- Early correlations (core films): popularity tracks cast fame (r ≈ 0.6) and Premieres (0.36) more than
  director fame (0.23); documentaries are negative for popularity (−0.52) and positive for quality
  (+0.38); the two targets correlate at only 0.10.
