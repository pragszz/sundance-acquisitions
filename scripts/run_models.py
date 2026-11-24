"""Walk-forward training for the Sundance acquisitions shortlist (docs/AGENT_SPEC.md, section 2).

Reads only data/analysis.csv. Writes, in results/:
    predictions.csv   film_id, test_year, approach, score, rank, picked   (main run, core films)
    coefficients.csv  test_year, approach, feature, coef                  (ridge, standardised features)
    tuning.csv        test_year, approach, chosen_params, val_mse
    predictions_robustness.csv  same columns + variant                    (R2 and R3 inputs for evaluate.py)

Run from the repo root:  python scripts/run_models.py            (main + robustness)
                          python scripts/run_models.py --no-robustness
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from columns import (FEATURES, NULLABLE_FEATURES, TARGET_A, TARGET_B, OUTCOMES,  # noqa: E402
                     BASELINE_SCORE, BASELINE_TIEBREAK, RAW_HELPERS)

TEST_YEARS = [2017, 2018, 2019, 2020, 2021, 2022]
K = 10
SEED = 0
FORBIDDEN_INPUTS = set(OUTCOMES) | set(RAW_HELPERS)

RIDGE_GRID = [{"alpha": a} for a in [0.1, 1, 3, 10, 30, 100, 300]]
GBM_GRID = [{"max_depth": d, "learning_rate": lr, "max_iter": it, "min_samples_leaf": 20}
            for d, lr, it in itertools.product([2, 3], [0.03, 0.1], [100, 300])]


# ---------------------------------------------------------------- models

def usable_features(train):
    """FEATURES minus columns that are constant in the training rows (spec 2.2)."""
    feats = [c for c in FEATURES if train[c].nunique(dropna=False) > 1]
    assert not FORBIDDEN_INPUTS & set(feats), "outcome / raw helper in model inputs"
    return feats


def make_model(kind, params, feats):
    if kind == "ridge":
        nullable = [c for c in feats if c in NULLABLE_FEATURES]
        other = [c for c in feats if c not in NULLABLE_FEATURES]
        prep = ColumnTransformer(
            [("impute", SimpleImputer(strategy="median", add_indicator=True), nullable),
             ("rest", "passthrough", other)],
            verbose_feature_names_out=False)
        return Pipeline([("prep", prep), ("scale", StandardScaler()),
                         ("model", Ridge(random_state=SEED, **params))])
    return Pipeline([("model", HistGradientBoostingRegressor(random_state=SEED, **params))])


def fit(kind, params, train, target):
    feats = usable_features(train)
    with np.errstate(all="ignore"):  # macOS Accelerate emits spurious matmul warnings
        model = make_model(kind, params, feats).fit(train[feats], train[target])
    return model, feats


def predict(model, X):
    with np.errstate(all="ignore"):
        pred = model.predict(X)
    assert np.isfinite(pred).all(), "non-finite predictions"
    return pred


def tune(kind, grid, train, target, T):
    """Inner split: fit on years < T-1, validate on year T-1, pick lowest MSE (spec 2.4)."""
    inner_tr = train[train.fest_year < T - 1]
    inner_va = train[train.fest_year == T - 1]
    assert len(inner_va) > 0 and inner_tr.fest_year.max() < T - 1
    best = None
    for params in grid:
        model, feats = fit(kind, params, inner_tr, target)
        mse = mean_squared_error(inner_va[target], predict(model, inner_va[feats]))
        if best is None or mse < best[1]:
            best = (params, mse)
    return best


# ---------------------------------------------------------------- ranking

def add_tiebreak(df):
    """Fixed random order per film (numpy seed 0), independent of row order in the file."""
    ids = np.sort(df.film_id.unique())
    rand = pd.Series(np.random.RandomState(SEED).permutation(len(ids)), index=ids)
    return df.assign(_rand=df.film_id.map(rand))


def rank_within_year(test, score):
    """rank 1 = best score; ties by dir_max_votes, cast_max_votes, then fixed random order."""
    order = (test.assign(_score=np.asarray(score, dtype=float))
             .sort_values(["_score", BASELINE_SCORE, BASELINE_TIEBREAK, "_rand"],
                          ascending=[False, False, False, True]))
    out = pd.DataFrame({"film_id": order.film_id.values,
                        "score": order._score.values,
                        "rank": np.arange(1, len(order) + 1)})
    out["picked"] = out["rank"] <= K
    return out


def rule_scores(test):
    """Non-trained rankings (spec 2.5). Lexicographic keys packed into one numeric score."""
    big = 1e12  # larger than any vote count, so the section/doc flag dominates
    return {
        "baseline": test[BASELINE_SCORE].values.astype(float),
        "rule_premieres": (test.sec_premieres * big + test[BASELINE_SCORE]).values,
        # docs first; within each block by dir_mean_rating (1-10), NaN (filled 0) last
        "rule_doc_quality": (test.is_doc * 100 + test.dir_mean_rating.fillna(0)).values,
    }


# ---------------------------------------------------------------- walk-forward

def walk_forward(df, use_core=True, models=None, with_rules=True):
    """models: list of (approach_id, kind, target). Returns predictions, coefficients, tuning."""
    if models is None:
        models = [("A_ridge", "ridge", TARGET_A), ("B_ridge", "ridge", TARGET_B),
                  ("A_gbm", "gbm", TARGET_A), ("B_gbm", "gbm", TARGET_B)]
    pool = df[df.in_core] if use_core else df
    preds, coefs, tuning = [], [], []

    for T in TEST_YEARS:
        train = pool[pool.fest_year < T]
        test = pool[pool.fest_year == T]
        assert train.fest_year.max() < T
        assert not set(train.film_id) & set(test.film_id)
        assert len(test) > K

        scores = rule_scores(test) if with_rules else {}
        for approach, kind, target in models:
            grid = RIDGE_GRID if kind == "ridge" else GBM_GRID
            params, val_mse = tune(kind, grid, train, target, T)
            model, feats = fit(kind, params, train, target)
            X = test[feats]
            assert not FORBIDDEN_INPUTS & set(X.columns)
            scores[approach] = predict(model, X)
            tuning.append({"test_year": T, "approach": approach,
                           "chosen_params": json.dumps(params, sort_keys=True),
                           "val_mse": val_mse})
            if kind == "ridge":
                names = model.named_steps["prep"].get_feature_names_out()
                for f, c in zip(names, model.named_steps["model"].coef_):
                    coefs.append({"test_year": T, "approach": approach, "feature": f, "coef": c})

        for approach, s in scores.items():
            r = rank_within_year(test, s)
            r.insert(1, "test_year", T)
            r.insert(2, "approach", approach)
            preds.append(r)

    return (pd.concat(preds, ignore_index=True), pd.DataFrame(coefs), pd.DataFrame(tuning))


def check_predictions(preds, df, use_core=True):
    """Acceptance checks (spec 2.8)."""
    assert np.isfinite(preds.score).all(), "NaN / inf scores"
    assert (preds.groupby(["test_year", "approach"]).picked.sum() == K).all()
    pool = df[df.in_core] if use_core else df
    for T in TEST_YEARS:
        expected = set(pool.loc[pool.fest_year == T, "film_id"])
        for approach, g in preds[preds.test_year == T].groupby("approach"):
            assert set(g.film_id) == expected and len(g) == len(expected), (T, approach)
    assert not preds.duplicated(["film_id", "test_year", "approach"]).any()


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-robustness", action="store_true", help="skip R2 / R3 retraining")
    args = ap.parse_args()

    df = add_tiebreak(pd.read_csv(ROOT / "data" / "analysis.csv"))
    assert df.film_id.is_unique
    assert df[[c for c in FEATURES if c not in NULLABLE_FEATURES]].notna().all().all()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    preds, coefs, tuning = walk_forward(df)
    check_predictions(preds, df)
    preds.to_csv(out / "predictions.csv", index=False)
    coefs.to_csv(out / "coefficients.csv", index=False)
    tuning.to_csv(out / "tuning.csv", index=False)
    print(f"main: {len(preds)} prediction rows, approaches = {sorted(preds.approach.unique())}")
    print(tuning.to_string(index=False))

    if not args.no_robustness:
        rob = []
        # R2: in_core ignored (adds NEXT, Doc Premieres), all approaches
        p, _, _ = walk_forward(df, use_core=False)
        check_predictions(p, df, use_core=False)
        rob.append(p.assign(variant="R2_all_sections"))
        # R3: B retrained on the alternative shrinkage targets (core films)
        for m in ["m250", "m4000"]:
            tgt = f"shrunk_rating_{m}"
            p, _, _ = walk_forward(df, models=[("B_ridge", "ridge", tgt), ("B_gbm", "gbm", tgt)],
                                   with_rules=False)
            check_predictions(p, df)
            rob.append(p.assign(variant=f"R3_{m}"))
        # one file per variant, same columns as predictions.csv (names evaluate.py expects)
        names = {"R2_all_sections": "predictions_r2.csv",
                 "R3_m250": "predictions_r3_m250.csv", "R3_m4000": "predictions_r3_m4000.csv"}
        for p in rob:
            p.drop(columns="variant").to_csv(out / names[p.variant.iloc[0]], index=False)
        rob = pd.concat(rob, ignore_index=True)
        rob.to_csv(out / "predictions_robustness.csv", index=False)
        print(f"robustness: {len(rob)} rows, variants = {sorted(rob.variant.unique())}")

    print("all acceptance checks passed")


if __name__ == "__main__":
    main()
