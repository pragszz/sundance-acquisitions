# Limitations (draft, Neeti, Tue 24 Nov)

What the evaluation can and can't establish. Written before any real model result exists:
revisit when `results/predictions.csv` is in. The slide version is slide 5 of the deck.

## What is measured vs. what the organisation values
- **IMDb votes are not streaming views.** They measure engagement on one site, whose users are
  not the service's subscribers.
- **Price is unobserved.** Ranking by expected outcome ignores cost. The baseline's famous
  directors may be good picks that are also the most expensive.
- **Outcomes are partly caused by distribution.** A film bought and promoted by a large
  distributor collects more votes. We predict what happened, not what a bid would cause.

## Quality is not independent of popularity
- `shrunk_rating` pulls low-vote films toward the mean (m = 1,000; 24% of core films have fewer
  than 1,000 votes), so few-vote films rarely reach its top 10.
- Across all core films the two targets barely correlate (0.10). At the top they overlap: each
  test year, 3-6 of the hindsight-best 10 on quality are also in the top 10 on popularity
  (2017: 6, 2018: 3, 2019: 3, 2020: 4, 2021: 4, 2022: 4).
- Perfect lists scored on the other outcome: best-by-popularity closes 0.32 of the quality gap,
  best-by-quality closes 0.58 of the popularity gap (mean of 6 years).
- So some apparent trade-off "agreement" is built into the metric. R3 (m = 250, 4,000) tests it.

## Fiction and documentary
- Pooled over the 706 core films, log votes and IMDb rating look unrelated (r = 0.01). Within
  fiction r = 0.38, within documentaries r = 0.23. Documentaries rate higher (7.1 vs. 6.4 on
  average) but draw far fewer votes (median 1,130 vs. 9,698), which hides the link when pooled.
- So part of the difference between A and B may simply be fiction vs. documentary. Check the
  share of documentaries in each list when the results are in.

## Time
- **Today's votes for earlier films.** A director's earlier film may have gained votes because
  of this Sundance film, which flatters director and cast fame. Training labels are also today's
  outcomes. We simulate the decision rule, not a fully reconstructed January.
- **Older films have had longer to collect votes.** Z-scoring within year handles the level.
  It does not handle different growth rates by type of film.

## Small sample
- Six test years and 10 picks a year. One big hit changes a year's mean.
- **The 90% bootstrap interval is too narrow with six years.** Between two random rankings it
  excludes zero in 18.9% (popularity) and 20.5% (quality) of pairs, where 10% is nominal
  (`python tests/bootstrap_coverage.py`). Two random rankings also produce 5+ wins of 6 for a
  given one of them in 11% of pairs. Several approaches tested on two outcomes make a chance
  "win" likelier still.
- How to present it: per-year table next to the mean; no claim from an interval alone.

## Coverage and matching
- 2012-13 missing (no competition lineups on Wikipedia). 2021-22 were online festivals with
  fewer films (59 and 64 vs. 83-86): see R1.
- NEXT and Doc Premieres are inconsistent on Wikipedia and excluded from the main analysis: see R2.
- Matching by Wikidata alone was weakest for World Documentary; the director-checked fallback
  brought matches to 841 of 841. Five titles that IMDb treats as TV are excluded.
- "Top-3 cast" follows IMDb's principals order and sometimes misses a known actor. Documentaries
  mostly have no cast features.

## The baseline has a ceiling
- It ranks first-time directors last (no prior votes) and every test year has more than 10
  directors with votes, so it never picks one. 24 of the 60 hindsight top-10 films by popularity
  were by first-time directors. This is hindsight about what the rule cannot reach; it does not
  show that a model would find them.
