"""How often does the spec's 90% bootstrap interval "find" a difference between two RANDOM
rankings? Nominal rate: 10%. Supports the sample-size point in docs/LIMITATIONS.md.

Usage: python tests/bootstrap_coverage.py     (about a minute)
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import evaluate as ev  # noqa: E402

N_PAIRS = 4000


def main():
    films = ev.load_analysis()
    core = films[films.in_core]
    rng = np.random.default_rng(1)
    draws = ev.bootstrap_years(len(ev.TEST_YEARS))
    for name, y in ev.TARGETS.items():
        diffs = []
        for year in ev.TEST_YEARS:
            v = core[core.fest_year == year][y].to_numpy()
            best = np.sort(v)[-ev.K:].mean()

            def random_gaps():
                return np.array([(v[rng.choice(len(v), ev.K, replace=False)].mean() - v.mean())
                                 / (best - v.mean()) for _ in range(N_PAIRS)])
            diffs.append(random_gaps() - random_gaps())
        diffs = np.array(diffs).T                              # pairs x years
        lo, hi = np.array([ev.interval(d, draws) for d in diffs]).T
        print(f"{name}: interval excludes zero in {((lo > 0) | (hi < 0)).mean():.1%} of random "
              f"pairs (nominal 10%); 5+ wins of 6: {((diffs > 0).sum(1) >= 5).mean():.1%}")


if __name__ == "__main__":
    main()
