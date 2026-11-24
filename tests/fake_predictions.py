"""Write FAKE predictions with Archit's columns, so evaluate.py can be built before
run_models.py exists. Scores come from random linear weights, not from any training, and no
outcome column is used. The FAKE marker makes evaluate.py watermark every chart.

Usage: python tests/fake_predictions.py [out_dir]     (default: results_fake/, gitignored)
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from columns import FEATURES, NULLABLE_FEATURES  # noqa: E402
from evaluate import K, TEST_YEARS, load_analysis  # noqa: E402

APPROACHES = ["baseline", "A_ridge", "B_ridge", "A_gbm", "B_gbm", "rule_premieres",
              "rule_doc_quality"]


def rank_frame(film_ids, scores, year, approach):
    d = pd.DataFrame({"film_id": film_ids, "test_year": year, "approach": approach,
                      "score": scores})
    d = d.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    d["picked"] = d["rank"] <= K
    return d


def fake_ridge(films, year, approach, rng):
    """Random coefficients on real standardised features: score and coefficients agree,
    which is what the explanation code needs to be tested on."""
    core = films[films.in_core]
    train, test = core[core.fest_year < year], core[core.fest_year == year]
    score, coefs = np.zeros(len(test)), []
    names = list(FEATURES) + [f"missingindicator_{f}" for f in NULLABLE_FEATURES]
    for name in names:
        base = name.replace("missingindicator_", "")
        if name != base:
            tr, te = train[base].isna().astype(float), test[base].isna().astype(float)
        else:
            med = train[base].median()
            tr, te = train[base].fillna(med), test[base].fillna(med)
        if tr.std(ddof=0) == 0:
            continue
        b = rng.normal(0, 0.2)
        score += b * ((te - tr.mean()) / tr.std(ddof=0)).to_numpy()
        coefs.append({"test_year": year, "approach": approach, "feature": name, "coef": b})
    return rank_frame(test.film_id.to_numpy(), score + 0.5, year, approach), coefs


def build(films, seed=0, core_only=True):
    rng = np.random.default_rng(seed)
    pool = films[films.in_core] if core_only else films
    preds, coefs = [], []
    for year in TEST_YEARS:
        ids = pool.loc[pool.fest_year == year, "film_id"].to_numpy()
        for app in APPROACHES:
            if core_only and app.endswith("_ridge"):
                p, c = fake_ridge(films, year, app, rng)
                coefs += c
            else:
                p = rank_frame(ids, rng.normal(size=len(ids)), year, app)
            preds.append(p)
    return pd.concat(preds, ignore_index=True), pd.DataFrame(coefs)


def write(out, with_robustness=True):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "FAKE").write_text("Random predictions for testing evaluate.py. Not results.\n")
    films = load_analysis()
    pred, coef = build(films)
    pred.to_csv(out / "predictions.csv", index=False)
    coef.to_csv(out / "coefficients.csv", index=False)
    if with_robustness:
        build(films, seed=1, core_only=False)[0].to_csv(out / "predictions_r2.csv", index=False)
        for i, m in enumerate((250, 4000)):
            r3 = build(films, seed=2 + i)[0]
            r3[r3.approach.str.startswith("B_")].to_csv(
                out / f"predictions_r3_m{m}.csv", index=False)


if __name__ == "__main__":
    write(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results_fake")
