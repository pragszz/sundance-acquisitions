"""Single source of truth for the columns of data/analysis.csv.

Import these lists in every modelling / evaluation script instead of typing column names:
    from columns import ID_COLS, FEATURES, BASELINE_SCORE, TARGET_A, TARGET_B, OUTCOMES

Rule: a column in OUTCOMES must never be used as a model input.
"""

# identifiers and filters (not model inputs)
ID_COLS = ["film_id", "tconst", "fest_year", "section", "in_core", "title", "imdb_title"]

# --- features: everything here was knowable in January of fest_year ---
DIRECTOR_FEATURES = [
    "n_directors",
    "dir_n_prior",            # max over the film's directors of # prior feature films
    "dir_debut",              # 1 if no director has a prior feature film
    "dir_n_prior_shorts",     # max over directors of # prior short films
    "dir_log_max_votes",      # log1p(max votes over all directors' prior features); 0 if debut
    "dir_mean_log_votes",     # mean of log1p(votes) over directors' prior features; 0 if debut
    "dir_mean_rating",        # mean IMDb rating of directors' rated prior features; NaN if none
    "dir_years_since_first",  # fest_year - year of directors' first prior feature; 0 if debut
]
CAST_FEATURES = [
    "cast_n",                 # number of billed actors found (0-3)
    "has_cast",               # 1 if cast_n > 0 (most documentaries have none)
    "cast_max_n_prior",       # max over top-3 actors of # prior feature films
    "cast_log_max_votes",     # log1p(max votes over top-3 actors' prior features); 0 if none
    "cast_mean_log_votes",    # mean of log1p(votes) over their prior features; 0 if none
    "cast_mean_rating",       # mean rating of their rated prior features; NaN if none
]
FILM_FEATURES = ["runtime", "is_doc"]
GENRES = ["Drama", "Comedy", "Biography", "Crime", "Mystery", "Horror", "Romance",
          "Thriller", "History", "Music"]
GENRE_FEATURES = [f"genre_{g.lower()}" for g in GENRES]
SECTIONS = ["US Dramatic", "US Documentary", "World Dramatic", "World Documentary",
            "Premieres", "Midnight", "NEXT", "Doc Premieres"]
SECTION_FEATURES = ["sec_" + s.lower().replace(" ", "_") for s in SECTIONS] + ["world_section"]

FEATURES = DIRECTOR_FEATURES + CAST_FEATURES + FILM_FEATURES + GENRE_FEATURES + SECTION_FEATURES
# features that may be NaN by construction (impute inside each training fold, never globally)
NULLABLE_FEATURES = ["dir_mean_rating", "cast_mean_rating"]

# --- baseline ranking score (raw, not a model) ---
BASELINE_SCORE = "dir_max_votes"           # director's best prior vote count
BASELINE_TIEBREAK = "cast_max_votes"       # then cast fame, then fixed random seed

# --- outcomes: measured on IMDb today; NEVER model inputs ---
TARGET_A = "log_votes_z"                   # popularity, z-scored within fest_year
TARGET_B = "shrunk_rating"                 # quality, Bayesian-shrunk rating (m = 1000)
OUTCOMES = ["num_votes", "log_votes", "log_votes_z", "avg_rating",
            "shrunk_rating", "shrunk_rating_m250", "shrunk_rating_m4000"]

# raw helper columns kept for the baseline and for explaining shortlists
RAW_HELPERS = ["dir_max_votes", "cast_max_votes"]
