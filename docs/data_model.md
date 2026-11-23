# Data model

One row of the final dataset = **one film at one Sundance edition** (`film_id`).
Every other table either describes that film or is used to compute its features and outcomes.

Tables fall into three layers:

1. **Raw** – downloaded as-is (IMDb) or collected by hand/scraper (Wikipedia).
2. **Link** – connects a festival film to IMDb and to its people.
3. **Derived** – features, outcomes, the analysis table, and model outputs.

```mermaid
erDiagram
    %% ---------- RAW: Wikipedia ----------
    lineups {
        string film_id PK "e.g. 2018_usdram_07"
        string title
        int    fest_year
        string section "US Dramatic, World Documentary, Premieres, Doc Premieres, NEXT, Midnight, ..."
        bool   in_core "section listed in every year 2014-2022"
        string wiki_director "name as listed on Wikipedia"
        string wiki_page "film's Wikipedia page, if linked"
        string also_listed_in "other section, if cross-listed"
    }

    %% ---------- LINK ----------
    film_imdb_match {
        string film_id PK, FK
        string tconst FK
        string match_method "wikidata | title_year_director | manual"
    }

    film_people {
        string film_id FK
        string nconst FK
        string role "director | cast"
        int    billing_order "1-3 for cast"
    }

    %% ---------- RAW: IMDb ----------
    title_basics {
        string tconst PK
        string titleType "movie, short, tvSeries, ..."
        string primaryTitle
        int    startYear
        int    runtimeMinutes
        string genres
    }

    title_crew {
        string tconst PK, FK
        string directors "comma list of nconst"
    }

    title_principals {
        string tconst FK
        int    ordering
        string nconst FK
        string category "actor, actress, self, director, ..."
    }

    title_ratings {
        string tconst PK, FK
        float  averageRating
        int    numVotes
    }

    name_basics {
        string nconst PK
        string primaryName
    }

    %% ---------- DERIVED ----------
    person_prior_films {
        string film_id FK "festival film whose cutoff applies"
        string nconst FK
        string prior_tconst FK "earlier title by this person"
        int    prior_year "must be < fest_year"
    }

    film_features {
        string film_id PK, FK
        int    dir_n_prior
        float  dir_max_votes
        float  dir_mean_votes
        float  dir_mean_rating
        bool   dir_debut
        int    dir_n_prior_shorts
        float  cast_max_votes
        float  cast_mean_votes
        float  cast_mean_rating
        int    runtime
        bool   is_doc
        string main_genre
        string section
        bool   world_section
    }

    film_outcomes {
        string film_id PK, FK
        int    num_votes
        float  log_votes
        float  log_votes_z "standardised within fest_year"
        float  avg_rating
        float  shrunk_rating "(v*R + m*C)/(v+m)"
    }

    predictions {
        string film_id FK
        int    test_year
        string approach "baseline | A_popularity | B_quality"
        float  score
        int    rank
        bool   picked "rank <= 10"
    }

    evaluation {
        int    test_year
        string approach
        string metric "mean_outcome | hit_rate | gap_to_perfect"
        string outcome "popularity | quality"
        float  value
    }

    lineups          ||--o| film_imdb_match  : "matched to"
    film_imdb_match  }o--|| title_basics     : "tconst"
    title_basics     ||--o| title_crew       : "tconst"
    title_basics     ||--o{ title_principals : "tconst"
    title_basics     ||--o| title_ratings    : "tconst"
    name_basics      ||--o{ title_principals : "nconst"
    lineups          ||--o{ film_people      : "has people"
    name_basics      ||--o{ film_people      : "nconst"
    film_people      ||--o{ person_prior_films : "earlier work"
    title_basics     ||--o{ person_prior_films : "prior_tconst"
    lineups          ||--|| film_features    : "features"
    lineups          ||--o| film_outcomes    : "outcomes"
    lineups          ||--o{ predictions      : "scored"
    predictions      }o--o{ evaluation       : "aggregated into"
```

## How each table is built

| Table | Layer | Built from | Key | Rows (approx.) |
|---|---|---|---|---|
| `lineups` | Raw | Wikipedia pages, 2014–2022 ("List of films at the 20XX Sundance Film Festival" for 2014–15, "20XX Sundance Film Festival" for 2016–22). 2012–13 dropped: Wikipedia has no competition lineups for them. `in_core` marks the 6 sections listed every year (4 competitions, Premieres, Midnight); NEXT (missing 2016, 2018) and Doc Premieres (missing 2016, 2017, 2021, 2022) are kept for robustness only | `film_id` | 841 (710 core) |
| `title_basics`, `title_crew`, `title_principals`, `title_ratings` | Raw | `datasets.imdbws.com` (`scripts/download_imdb.py`) | `tconst` (+`ordering`) | millions |
| `name_basics` | Raw | `datasets.imdbws.com` | `nconst` | millions |
| `film_imdb_match` | Link | `scripts/match_imdb.py`: 1) manual overrides (`data/manual_matches.csv`); 2) Wikipedia link → Wikidata P345 (759); 3) title + year ±1 confirmed by director surname via `name_basics` (75); 4) director's only feature in year ±1, for retitled films (3). `director_ok` checks IMDb's directors against Wikipedia's for every match; `exclude_reason` flags the 5 titles IMDb treats as TV | `film_id` | 841 (100% matched; 836 usable, 706 core) |
| `film_people` | Link | `title_crew.directors` + `title_principals` (category actor/actress, top 3 by `ordering`) | (`film_id`, `nconst`, `role`) | ~4,000 |
| `person_prior_films` (= `data/prior_credits.csv`) | Derived | every title in `title_crew` / `title_principals` for that `nconst` with `startYear < fest_year` | (`film_id`, `nconst`, `prior_tconst`) | tens of thousands |
| `film_features` | Derived | aggregate `person_prior_films` ⨝ `title_ratings` per film and role; film info from `title_basics`; section from `lineups` | `film_id` | ~1,000 |
| `film_outcomes` | Derived | `title_ratings` for the matched `tconst` | `film_id` | ~1,000 |
| **`analysis`** (= `data/analysis.csv`) | Derived | `film_features` ⨝ `film_outcomes` ⨝ `lineups`, built by `scripts/build_analysis.py`. **The submitted dataset.** Final column names and meanings: `scripts/columns.py` (they differ slightly from the diagram above, e.g. votes features are log-transformed) | `film_id` | 836 (706 core) |
| `predictions` | Output | walk-forward models (train years < `test_year`; first fold trains on 2014–2016) | (`film_id`, `approach`) | ~460 core films per approach (2017–2022) |
| `evaluation` | Output | `predictions` vs. `film_outcomes` per year | (`test_year`, `approach`, `metric`, `outcome`) | small |

## Rules that keep it leak-free

- **Cutoff is per festival film, not per person.** The same director appearing in 2014 and 2019 gets two different histories; that's why `person_prior_films` is keyed by `film_id`, not `nconst`.
- **Prior work = `startYear < fest_year`** and `titleType = movie` (shorts counted separately in `dir_n_prior_shorts`). Same-year titles are excluded.
- **Documentaries:** principals are usually `self`, not `actor`/`actress` → cast features are missing for docs; `is_doc` lets the model handle that.
- **Outcomes never feed features.** `film_outcomes` is joined only at the end, and in `predictions` only for years < `test_year`.
- **Known leak (state it):** `title_ratings` for prior films is today's snapshot (see `data/raw/imdb/SNAPSHOT_DATE.txt`), not January of the festival year.
