# Project plan: Sundance acquisitions

**Decision.** A streaming service's acquisitions team sees ~83 films per Sundance edition (core sections) and can bid seriously on K = 10. Which 10?
**Approaches.** Baseline = top 10 by director's best prior IMDb votes. A = model predicting popularity. B = model predicting quality.
**Evaluation.** Walk-forward: test years 2017–2022, each trained only on earlier years (first fold trains on 2014–2016).

---

## 1. What is done (as of Tue 24 Nov)

| Step | Result |
|---|---|
| IMDb datasets downloaded | 5 files, snapshot dates recorded |
| Sundance lineups scraped from Wikipedia | 841 films, 2014–2022. 2012–13 dropped (Wikipedia has no competition lineups) |
| Core sections defined | 710 films in the 6 sections listed every year (4 competitions, Premieres, Midnight). NEXT and Doc Premieres kept for robustness only |
| Every film matched to IMDb | 841 / 841, no duplicate IDs; 836 usable (5 TV titles flagged), **706 in core** |
| Data model documented | `docs/data_model.md` |
| **Analysis table built** | `data/analysis.csv`: 836 films (706 core) × 35 features + outcomes; leakage checks pass. Audit trail of every prior credit in `data/prior_credits.csv` |
| Training + evaluation spec | `docs/AGENT_SPEC.md` (exact rules for `run_models.py` and `evaluate.py`) |

**Not done yet:** models, evaluation, shortlists, slides, README.

## 2. Files: what each one is and whether the pipeline uses it

### Pipeline: run in this order

| # | Script | Reads | Writes |
|---|---|---|---|
| 1 | `scripts/download_imdb.py` | datasets.imdbws.com | `data/raw/imdb/*.tsv.gz` |
| 2 | `scripts/fetch_wikipedia.py` | Wikipedia API | `data/raw/wikipedia/<year>.json` |
| 3 | `scripts/build_lineups.py` | `data/raw/wikipedia/` | `data/lineups.csv` |
| 4 | `scripts/fetch_wikidata_ids.py` | `data/lineups.csv`, Wikidata API | `data/raw/wikidata_imdb.csv` |
| 5 | `scripts/match_imdb.py` | lineups, wikidata ids, `data/manual_matches.csv`, IMDb raw | `data/film_imdb_match.csv` |
| 6 | `scripts/build_analysis.py` (column names in `scripts/columns.py`) | match table + IMDb raw | `data/analysis.csv`, `data/prior_credits.csv` |
| 7 | `scripts/run_models.py` *(to do, Archit)* | `data/analysis.csv` | `results/predictions.csv`, `coefficients.csv`, `tuning.csv` |
| 8 | `scripts/evaluate.py` *(to do, Neeti)* | predictions + analysis | `results/metrics_*.csv`, shortlists, charts |

### Data files

| File | Role | Keep? |
|---|---|---|
| `data/raw/imdb/*.tsv.gz` (5 files, ~1.4 GB) | Raw IMDb. Gitignored, re-created by step 1 | Keep locally, never commit |
| `data/raw/imdb/SNAPSHOT_DATE.txt` | Date of each IMDb snapshot (outcomes depend on it) | Keep, commit |
| `data/raw/wikipedia/*.json` | Cached Wikipedia pages (exact revision used) | Keep, commit |
| `data/raw/wikidata_imdb.csv` | Wikipedia page → IMDb ID lookup | Keep, commit |
| `data/manual_matches.csv` | 4 hand-checked matches, with notes | Keep, commit (**hand-made input**) |
| `data/lineups.csv` | One row per festival film | Keep, commit |
| `data/film_imdb_match.csv` | Festival film → IMDb ID, with match method + checks | Keep, commit |
| `data/analysis.csv` | **The submitted dataset.** One row per film: features + outcomes | Keep, commit |
| `data/prior_credits.csv` | Audit trail: every earlier credit behind each director/cast feature, with names and titles | Keep, commit |

The model reads only `data/analysis.csv`. Everything above it exists to build that one file.

---

## 3. Remaining work

### 3a. Analysis table (`build_analysis.py` → `data/analysis.csv`): **done**
Final column names are in `scripts/columns.py`; the list below is the original design.
- Exclude rows with `exclude_reason` set.
- **Director features:** `dir_n_prior`, `dir_max_votes`, `dir_mean_votes`, `dir_mean_rating`, `dir_debut`, `dir_n_prior_shorts`. Prior = IMDb `movie` with `startYear < fest_year`.
- **Cast features (top-3 actor/actress by `ordering`):** `cast_max_votes`, `cast_mean_votes`, `cast_mean_rating`, `cast_n_prior`, `has_cast`.
- **Film info:** `runtime`, `is_doc`, `main_genre`. Section one-hots, `world_section`, `in_core`.
- **Outcomes:** `num_votes`, `log_votes`, `log_votes_z` (z-score within `fest_year`), `avg_rating`, `shrunk_rating = (v·R + m·C)/(v+m)` with m fixed in advance (default 1,000), plus variants for m = 250 and 4,000.
- Sanity checks: no feature uses `startYear >= fest_year`; rows per year; missing-value counts.

### 3b. Models and evaluation (`run_models.py`, `evaluate.py`): exact rules in `docs/AGENT_SPEC.md`
- **Baseline:** rank by `dir_max_votes`; tie-break by `cast_max_votes`, then a fixed random seed.
- **A:** ridge → `log_votes_z`. **B:** ridge → `shrunk_rating`. Then gradient boosting for both, if time.
- Tune hyperparameters **inside each fold only** (validate on the last training year).
- Per test year and approach: mean outcome of the 10 picks (both outcomes), hit rate vs. hindsight top 10, normalised gap to perfect `(picks − random) / (best − random)`. Bootstrap intervals.
- Extra simple rules for "could a simple rule do this?": Premieres-first-then-director-fame; best-rated documentary directors.
- **Robustness:** without 2021–22 (online festivals); including NEXT + Doc Premieres; shrinkage m sensitivity.

### 3c. Shortlists and story
- Shortlists for one clear test year (e.g. 2019): baseline vs. A vs. B side by side.
- Films in only one list, and why (feature values / coefficients).
- Trade-off chart: each approach scored on both outcomes.
- Coefficient plot for the ridge models.

### 3d. Presentation (12 min)
1. Problem and decision (K = 10, what a good pick is), 1.5 min
2. Data: sources, one row = one film, matching, leak-free features, 2.5 min
3. Approaches and evaluation design, 2 min
4. Results: metrics table, trade-off chart, the shortlists, 4 min
5. Limitations and what the evaluation can't establish, 2 min

### 3e. Final submission
- `run_all.py` (or README steps) that rebuilds everything from scratch.
- README: what it does, how to run it, data sources with licences and snapshot dates, folder map.
- Commit everything except raw IMDb.

---

## 4. Who does what

Each person owns one layer end to end, and presents that part.

### Pragya: data (owns `data/analysis.csv`)
- 3a: `build_analysis.py`, features + outcomes, sanity checks.
- **Today:** agree on the column list in 3a with Archit and Neeti so they can code against it before the file exists.
- Data stats for slides: films per year/section, match rate by section (Wikidata-only 74% World Doc vs. 99% U.S. Dramatic → 100% after the director-checked fallback), share of debuts, share of docs.
- 3e: README, data sources, `run_all.py`, repo cleanup.
- **Presents:** section 2 (data), and fields data questions.

### Archit: models (owns `results/predictions.csv`)
- 3b, the modelling half: baseline, A, B, the walk-forward loop, hyperparameter tuning inside each fold, gradient boosting if time.
- Extra simple rules (Premieres-first-then-director-fame; best-rated documentary directors), as more rows in the predictions file.
- Ridge coefficients for the coefficient plot.
- Can start **today** on a fake `analysis.csv` with the agreed columns, then swap in the real one.
- Output: `results/predictions.csv` (`film_id, test_year, approach, score, rank, picked`), `results/coefficients.csv`.
- **Presents:** section 3 (approaches, walk-forward design).

### Neeti: evaluation, shortlists and story (owns `results/metrics.csv` and the deck)
- 3b, the evaluation half: mean outcome of picks (both outcomes), hit rate, normalised gap to perfect, bootstrap intervals, robustness checks (without 2021–22; with NEXT + Doc Premieres; shrinkage m).
- 3c: shortlist comparison, "only in one list" analysis, trade-off chart, coefficient plot.
- 3d: builds the deck; writes sections 1 and 5 (decision framing, limitations).
- Collects likely Q&A questions from the brief's four guiding questions and assigns each to an owner.
- Can start **today**: metric functions tested on a fake predictions file with Archit's columns.
- **Presents:** section 1, results (section 4), and section 5.

### Handoffs
| What | From → To | By |
|---|---|---|
| Column list for `analysis.csv` | Pragya → Archit, Neeti | Tue 24, now |
| Column list for `predictions.csv` | Archit → Neeti | Tue 24, now |
| `data/analysis.csv` | Pragya → Archit, Neeti | Tue 24, night |
| `results/predictions.csv` | Archit → Neeti | Wed 25, midday |
| Data stats + charts | Pragya → Neeti | Wed 25, afternoon |
| Full deck draft | Neeti → all | Wed 25, night |

## 5. Timeline

| Day | Pragya | Archit | Neeti |
|---|---|---|---|
| **Tue 24** | Build `analysis.csv`, checks | Walk-forward loop + baseline on fake data | Metric functions on fake predictions; slides 1–3 (problem, decision, data outline); limitations draft |
| **Wed 25** | Data stats/charts; README draft | Real runs: ridge A/B, simple rules; GBM if time | Metrics, robustness, shortlists, "only in one list", trade-off chart; full deck |
| **Thu 26** | **Morning: timed rehearsal** (12 min); everyone answers one question on each other's part. **Then: presentation** | | |
| **28 Nov – 1 Dec** | `run_all.py`, README, cleanup, final commit | Fix anything raised in Q&A; freeze `results/` | Check the submission matches the slides |

## 6. Limitations to present
- IMDb votes ≠ streaming views (what's observed vs. what the organisation values).
- Outcomes are partly caused by distribution: a well-promoted film gets more votes.
- Director/cast fame uses **today's** votes for earlier films, and training labels are today's outcomes: we simulate the decision rule, not a fully reconstructed January decision (the brief allows this).
- Price is unobserved: the baseline may be "right" but expensive.
- Matching bias: Wikidata-only matching was weakest for World Documentary; handled with the director-checked fallback.
- 2012–13 missing; 2021–22 were online festivals → check results without them.
- NEXT / Doc Premieres are inconsistent on Wikipedia → excluded from the main analysis.
