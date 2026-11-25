# Likely questions (draft, Neeti, Tue 24 Nov)

Built from the brief's four guiding questions. Six minutes of questions, and anyone can be asked
about any part, so read all of it. **Owner** answers first; **backup** steps in.
`[RESULT]` = needs the real results; do not guess before then.
Owners are suggestions until Pragya and Archit agree.

Figures are for core films in the six test years unless stated, computed from `data/analysis.csv`.

## Five to rehearse first
1. Isn't B just picking documentaries? (2.4)
2. How far does a simple rule get you? (2.1)
3. Aren't you using votes from the future? (3.1)
4. Six years and ten picks: how do you know it isn't luck? (3.4)
5. Votes aren't streaming views, so what have you measured? (1.2)

---

## 1. What is ranked, and is the outcome what the organisation values?

**1.1 What exactly do you predict?** *Owner: Archit. Backup: Neeti.*
Two things, separately. A predicts log votes compared with films of the same festival year. B
predicts the IMDb rating, pulled toward the average when votes are few. Predictions are used only
to rank one year's films and take ten.

**1.2 Votes aren't streaming views. What have you measured?** *Owner: Neeti. Backup: Pragya.*
Public engagement on one site. It is observable for every film, which viewing data is not. The gap:
IMDb users are not subscribers, and a service cares about retention and cost too. So we claim
"ranks films by later IMDb attention or rating", not "makes money".

**1.3 A well-distributed film gets more votes. Are you predicting marketing?** *Owner: Neeti.
Backup: Archit.*
Partly. Outcomes include who bought and promoted the film. We predict what happened, not what our
bid would cause, so a high prediction is not evidence that buying it would add value.

**1.4 Why shrink the rating, and why 1,000?** *Owner: Archit. Backup: Pragya.*
Ratings from few votes are noisy: 24% of core films have under 1,000 votes. m = 1,000 was fixed in
advance. As a check on the outcome itself, the hindsight best ten share 52 of 60 films with
m = 250 and 50 of 60 with m = 4,000. R3: retrained on either, B keeps 9 of its 10 picks on
average, and still beats director fame in all six years (gap closed 0.54 with m = 250, 0.37 with
m = 4,000, against 0.47 at m = 1,000).

**1.5 Is your quality measure really separate from popularity?** *Owner: Neeti. Backup: Archit.*
Not fully. Shrinkage pulls low-vote films to the middle, so 3-6 of each year's best ten by quality
are also in the top ten by votes (24 of 60 in total). A perfect votes list closes 32% of the quality
gap, and a perfect quality list 58% of the votes gap.

## 2. Could a simple rule do it? What does the approach add?

**2.1 How far does a simple rule get you?** *Owner: Archit. Backup: Neeti.*
We test three: director fame (the baseline), Premieres first, and best-rated documentary directors.
In 2018 the baseline got 3 of the ten most voted, against about 1.2 for random picks. Premieres held
27 of the 60 top films by votes, so that rule is a serious rival. Over all six years, on votes:
director fame closes 0.44 of the gap, Premieres-first 0.38, A 0.70, and A beat both rules in all six
years. On rating: the documentary rule closes 0.49 and B 0.47; B beat it in only 2 of 6 years. So a
simple rule does about as well for acclaim, but not for audience.

**2.2 Why director fame as the baseline?** *Owner: Archit. Backup: Neeti.*
It is what a buyer could do without a model, it needs no training, and it is stronger than random,
which the brief asks for. Its ceiling is that it never picks a first-time feature director, who made
24 of the 60 most-voted films.

**2.3 What do the models add, and how do you show it?** *Owner: Neeti. Backup: Archit.*
Gap closed against the baseline, per year and on average, with wins out of six. A: 0.70 vs 0.44 on
votes, ahead in all six years; 43% of its picks were truly top ten by votes, against 25% for the
baseline and 13% for random. B: 0.47 vs −0.27 on rating, ahead in all six years; 32% of its picks
truly top ten by rating, against 12% and 13%. Six wins in six would happen by chance about 1 time in 64.
If the models do not clearly beat it, we say so: the brief grades the evaluation, not the win.

**2.4 Isn't B just picking documentaries, and A fiction?** *Owner: Neeti. Backup: Archit.*
Possibly in large part. Documentaries are 4 of the 60 best films on votes and 34 of the 60 on
quality, from a pool that is 33-45% documentary by year. `is_doc` is a model input.
The check is the share of documentaries in each list, and `rule_doc_quality`. Yes, largely: 92% of
B's picks are documentaries, 0% of A's and 15% of the baseline's. The documentary rule closes as much
of the rating gap as B (0.49 vs 0.47), so B mostly learned "documentary, and a longer film". We say
this on the "simple rule" slide rather than wait to be asked.

**2.5 Why ridge?** *Owner: Archit. Backup: Pragya.*
247-642 training films and 35 related features: a simple, stable model whose coefficients can be
read. Boosted trees are the check on whether flexibility helps. They didn't: 0.65 vs ridge's 0.70 on
votes (ridge ahead in 3 of 6 years), 0.38 vs 0.47 on rating (ridge ahead in 5 of 6).

## 3. What was known at the decision date? Could the data change the conclusion?

**3.1 Aren't you using information from the future?** *Owner: Pragya. Backup: Archit.*
Features use only titles released before the festival year, and each test year is ranked by models
trained on earlier years. Two leaks remain, and we state them: the votes of earlier films are
today's, and training labels are today's outcomes. So we test the decision rule, not a fully
rebuilt January, which the brief allows.

**3.2 Were runtime, genre and cast known in January?** *Owner: Pragya. Backup: Archit.*
Broadly, but we read them from IMDb as it is now. Runtime can change after a re-edit, genre tags can
be edited, and "top-3 cast" is IMDb's order, which sometimes misses a known actor.

**3.3 What is missing, and is it missing at random?** *Owner: Pragya. Backup: Neeti.*
No. Earlier director ratings are missing for 34% of core films (debuts or unrated) and cast ratings
for 35%. Only 20% of documentaries have cast, against all fiction films. They are imputed inside
each training fold with a missing-value flag; documentaries are also flagged.

**3.4 Six years and ten picks: how do you know it isn't luck?** *Owner: Neeti. Backup: Archit.*
We don't fully. Two random lists look different by our 90% interval 19-20% of the time, not 10%
(`tests/bootstrap_coverage.py`). One film can be a third of a year's votes (36% in 2021, 33% in
2017), though we score log votes, which softens that. So we show every year and claim nothing from
an interval alone.

**3.5 Would other test years change the answer?** *Owner: Neeti. Backup: Pragya.*
Perhaps. 2021-22 were online, with 59 and 64 films against 83-86, so random hits ten more often
(16-17% against 12%). R1 drops them: on the four in-person years A closes 0.66 vs 0.50 for director
fame on votes, and B 0.40 vs −0.33 on rating. Each still wins all four years on its own goal.

**3.6 How do you know the films match the right IMDb page?** *Owner: Pragya. Backup: Archit.*
All 841 matched with no duplicate IDs: 759 through Wikidata, 78 by title or director, 4 by hand. The
director on Wikipedia agreed for 828, could not be compared for 11, and differed for 2: duos listed under a
collective name (The Daniels, Bert & Bertie). For all 13 the title matches and the year is within one.
Five TV titles were excluded.

**3.7 Which films never got a chance?** *Owner: Pragya. Backup: Neeti.*
2012-13 (no line-ups on Wikipedia), and NEXT and Doc Premieres, which are listed unevenly. R2 adds
those two sections: A 0.73 vs 0.43 on votes, B 0.50 vs −0.22 on rating, both ahead in all six years.
A keeps about 9 of its 10 picks; B about 6, because NEXT and Doc Premieres add documentaries.

## 4. Where does it work, and where might it only look useful?

**4.1 When would you trust this?** *Owner: Neeti. Backup: Archit.*
As a screening aid: to order a long list before people watch the films, when the goal is stated as
attention or as rating. Films with cast and director history give it the most to work with.

**4.2 When does it look fine but isn't useful?** *Owner: Archit. Backup: Neeti.*
For first features and documentaries, where it has little history. When price matters, because the
best list may be the dearest. When the film must be new, since it learns from what worked before.

**4.3 Wouldn't the team just watch the films?** *Owner: Neeti. Backup: Pragya.*
They should. It ranks before screenings, to decide where to spend attention. It can't see whether
the film is good.

**4.4 Which list should the service use?** *Owner: Neeti. Backup: Archit.*
The brief asks for no recommendation, so we give a guide, not a verdict: it depends on whether they
want an audience (A's list) or acclaim (documentaries; the simple rule does as well as B), and on
price, which we can't see. The "mix" slide shows every split of the ten bids; 7 from A and 3 from B
is a little ahead of director fame on votes (0.48 vs 0.44) and well ahead on rating (0.00 vs −0.27).
We checked the splits after the main results, so they are a suggestion, not a tested result.

**4.5 What would you do next?** *Owner: Pragya. Backup: Neeti.*
Snapshot IMDb each January to remove the leak, add sale prices where public, and compare separate
fiction and documentary lists.

---

## Results filled in
All `[RESULT]` answers now come from `results/` (main run, R1-R3). Numbers are gap closed, mean of
the test years, unless stated.
