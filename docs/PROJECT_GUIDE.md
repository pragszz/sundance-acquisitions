# Project guide: Sundance acquisitions, slide by slide

**For:** Pragya, Archit and Neeti, to prepare the presentation and the Q&A.
**What it covers:** the whole project, from data to training to results and recommendations, in the
order of the 14 slides in `deck/sundance.html`. For each slide: what is on it, what to say, the detail
behind it, and the questions it invites. A technical appendix at the end covers the pipeline, the
features, the training and the evaluation in full.

Every number below comes from `data/analysis.csv` and `results/` (the same files the deck is built
from). If the models are re-run, rebuild the deck (`python deck/build_deck.py`) and re-check this guide.

---

## The project in one paragraph

A streaming service's acquisitions team goes to the Sundance Film Festival each January. About 80 films
premiere in the festival's six main sections; the team can afford serious bids on ten, and must choose
before anyone has seen the films. We rebuilt nine festivals (2014–2022, 706 films) from public data,
described each film with 35 clues a buyer has on day one (mainly the track records of its director and
cast), and compared three ways of picking ten: bidding on the most famous directors (the baseline), a
model trained to predict audience (IMDb votes, approach A), and the same model trained to predict
acclaim (IMDb rating, approach B). We tested them by replaying six Januaries (2017–2022), each time
training only on earlier festivals. **Result:** for audience, the model that reads the cast beats
director fame in every one of the six years (it closes 70% of the gap to the best possible ten, against
44%). For acclaim, a one-line rule (documentaries by well-rated directors) does as well as the model.
No single list wins both goals, so the team should decide its mix first; 7 bids from A and 3 from B
is a reasonable compromise.

## The current deck: "Ten Bids in Park City"

The deck (`deck/sundance.html`) tells the project as one story: **Maya**, head of acquisitions at a
streaming service, at Sundance in **January 2019**, with 83 films and ten bids. Maya is a stand-in; every
film and number is real. Charts are Plotly (`deck/charts.py`), one per slide where a chart proves the
headline. The detail for each slide is in the sections below; this table maps them.

| # | Slide headline | Presenter | Chart | Detail in this guide |
|---|---|---|---|---|
| 1 | Ten Bids in Park City | Pragya | — | The project in one paragraph |
| 2 | January 2019, Park City. Maya runs acquisitions for a streaming service. | Pragya | — | Slide 2 · The decision |
| 3 | On day one Maya has clues, not results (with *The Farewell* as the example) | Pragya | — | Slide 5 · clues; Appendix B · outcomes |
| 4 | To replay her job, we rebuilt nine Sundance festivals from public data | Pragya | — | Slide 4 · The data |
| 5 | Bid on famous directors? It catches only 4 of 2019's ten biggest films | Pragya | 2019 films by director fame, top ten in red | Slide 3 · Why the obvious rule fails |
| 6 | Let past festivals do the scoring: learn, rehearse, then bid | Archit | — | Slide 5 · The method (training, validation, test) |
| 7 | Same clues, different goals: A learned that casts sell, B that documentaries rate well | Archit | What each model learned | Slide 9 · Why the lists differ |
| 8 | January 2019: the ten each would bid on → the reveal | Archit | — (lists) | Slide 8 · Example, 2019 |
| 9 | One festival could be luck, so we replayed Maya's January six times | Archit | — (walk-forward grid) | Slide 5 · The test; Appendix E |
| 10 | In all six Januaries, each model beat director fame on its own goal | Archit | Year-by-year dumbbells | Slide 7 · Result 1 |
| 11 | For audience, the cast does most of the work. For acclaim, a one-line rule is enough | Neeti | Models vs simple rules | Slide 10 · Simple rules (+ cast-fame rule below) |
| 12 | No ten wins both goals, so she should set the mix before she flies in | Neeti | The bid mix | Slide 11 · The decision |
| 13 | The pattern holds under every check we tried, but votes are not views | Neeti | — | Slides 12–13 · Robustness and limits |
| 14 | What we would tell Maya | Neeti | — | Slide 14 · Recommendation |

The sections below are numbered by the earlier version of the deck; use the table to find each one.

**New since the earlier version: the cast-fame rule.** Ranking films simply by the cast's best earlier
film closes **61%** of the audience gap (director fame 44%, model A 70%). Model A beats this rule in 4 of
6 years. So the cast does most of the work; the model adds a modest edge on top. A "longest runtime" rule
closes 32% of the acclaim gap. Both are on slide 11 of the current deck.

Twelve minutes for 14 slides is about 50 seconds each. Slides 1 and 2 can be quick; slides 5, 8, 10 and
12 deserve the most time.

**Animated builds (one click each, arrow key or click):** slide 3 (clues → outcomes + *The Farewell*),
5 (83 films → her ten bids → the real top ten), 6 (rehearsal → real bid), 7 (model A → model B),
8 (the bids → the reveal), 11 (simple rules → the models), 12 (bids slide from all-A to all-B → the
7 + 3 split). On slide 10 the model dots lift off director fame's dots by themselves; on slide 9 the
grid fills one January at a time. Move the mouse to show the arrow controls; N shows the speaker
notes; F is full screen. The PDF shows every slide fully built, without motion.

## Four terms to use the same way

| Term | Meaning |
|---|---|
| **Core films** | Films in the six sections Wikipedia lists every year 2014–2022: US Dramatic, US Documentary, World Dramatic, World Documentary, Premieres, Midnight. 706 films. All main results use these. |
| **Audience / popularity** | IMDb vote count, on a log scale and compared only with films from the same festival year. Approach A predicts it. Colour: **blue**. |
| **Acclaim / quality** | IMDb rating, pulled toward the average when a film has few votes ("shrunk rating"). Approach B predicts it. Colour: **violet**. |
| **Gap closed (the %)** | How good a list of ten is: 0% = the average of a random ten, 100% = the best ten in hindsight. Below 0% = worse than random. Formula in the appendix. |

---

# Slide by slide

## Slide 1 · Title: "Bid on the cast, not the director." (Pragya)

**On the slide:** the title is our main finding. Subtitle: how a streaming service should choose ten of
~80 Sundance premieres before anyone has seen them. On the right, 83 tiles (the 83 core films of
Sundance 2018) with ten in black: the ten bids.

**What to say:** "We play a streaming service's acquisitions team at Sundance. This title is our
answer; the next twelve minutes are the evidence."

**Why the title is the answer:** the brief grades whether problem, data, method, evaluation and
conclusion fit together. Stating the conclusion first lets the audience check each slide against it.

---

## Slide 2 · The decision: "Every January, ~80 films premiere at Sundance. A streamer can bid seriously on ten." (Pragya)

**On the slide:** ≈80 films (59–86 a year in the six main sections), 10 bids, Day 1. Two goals in the
colours used throughout: **Audience** (IMDb votes, blue) and **Acclaim** (IMDb rating, violet).

**What to say:** the organisation, the opportunities, the limit K = 10, and what a good decision
achieves. These are the brief's first requirement.

**The detail behind it**
- Core films per year: 82 (2014), 82, 83, 84, 83, 83, 86, 59 (2021), 64 (2022). 2021 and 2022 were
  online festivals, so smaller.
- Distributors and streamers really do buy at Sundance, quickly and with little information. We name no
  company.
- Two goals because a service may want viewers (audience) or prestige, awards and reviews (acclaim).
  The brief does not require a trade-off, but our data shows a real one, so we use it.

**Likely questions**
- *Why ten?* It stands for a realistic budget of serious bids. The method works for any K; ten keeps the
  shortlists readable.
- *Why not all sections?* NEXT and Documentary Premieres are missing from Wikipedia in some years.
  Mixing them in would make the years incomparable. We check them separately (slide 12).

---

## Slide 3 · Why the obvious rule fails: "Director fame misses the breakouts: 2018's biggest film came from a director ranked 50th." (Pragya)

**On the slide:** a bar chart of all 83 core films of Sundance 2018, ordered left to right by how
famous the director was (the vote count of their best-known earlier film). Bar height = IMDb votes
today. The ten most famous directors are in black. *Hereditary* is the red spike in the middle.
On the right: **24 of 60**.

**What to say:** the obvious buyer's rule is "bid on the ten most famous directors". In 2018 that rule
caught 3 of the year's ten most-voted films (a random ten catches about 1.2). The year's biggest film,
*Hereditary* (478,583 votes), came from a first-time feature director ranked 50th of 83 by fame. Across
2017–2022, 24 of the 60 most-voted films (ten per year) were first features, and a fame ranking can
never pick a director with no earlier films.

**The detail behind it**
- The most famous director of 2018 (ranked 1st) made *Don't Worry, He Won't Get Far on Foot*: 33,717
  votes, 14th of 83.
- "Fame" = `dir_max_votes`, the most-voted earlier feature by any of the film's directors, counted only
  for films released before the festival year.
- Votes are today's (November 2026 snapshot). Height on the chart is linear, so the spike is real.

**Likely questions**
- *Isn't this one cherry-picked film?* The chart shows one year to make the point visible; the 24-of-60
  figure covers all six test years, and slide 7 scores the rule over all of them.
- *Is director fame a fair baseline?* Yes: it is what a buyer could do without a model, needs no
  training, and is clearly better than random (it closes 44% of the gap). The brief asks for a baseline
  that beats random, not a straw man.

---

## Slide 4 · The data: "We rebuilt nine festivals from public data: 841 films, every one matched to IMDb." (Pragya)

**On the slide:** three sources (Wikipedia, Wikidata, IMDb) and the funnel 841 → 836 → 706 → 459.

**What to say:** one row is one film at one festival. Wikipedia tells us which films premiered and in
which section; Wikidata gives most of them an IMDb ID; IMDb's public datasets give each director's and
actor's earlier films and every film's votes and rating.

**The detail behind it**

| Step | Source | What we got |
|---|---|---|
| Line-ups | Wikipedia pages "List of films at the 2014/2015 Sundance Film Festival" and "20XX Sundance Film Festival" (2016–2022), cached in `data/raw/wikipedia/` | 841 films with title, year, section and director |
| Link to IMDb | Wikipedia link → Wikidata item → IMDb ID (property P345) | 759 films |
| Fallback | Title + year (±1) on IMDb, accepted only if an IMDb director's surname matches Wikipedia's | 75 films |
| Renamed films | The director's only IMDb feature within a year of the festival | 3 films (e.g. *Halal Love (and Sex)* → *Halal Love*) |
| By hand | `data/manual_matches.csv`, each with a note | 4 films (e.g. *Reversal* was released as *Bound to Vengeance*) |
| Credits and outcomes | IMDb datasets: `title.basics`, `title.crew`, `title.principals`, `title.ratings`, `name.basics` (snapshot 23–24 Nov 2026) | directors, cast, earlier films, votes, ratings |

- **841 listed, 841 matched, no IMDb ID used twice.** IMDb's director agrees with Wikipedia's for 828;
  11 can't be compared automatically (e.g. teams credited under one name, like RKSS or The Mo
  Brothers); 2 differ only because Wikipedia uses the duo's collective name (The Daniels for *Swiss Army
  Man*, Bert & Bertie for *Troop Zero*). All 13 were checked by hand and are correct.
- **836 usable:** 5 titles are TV on IMDb (*jeen-yuhs*, *We Need to Talk About Cosby*, *Philly D.A.*,
  two specials); their votes are not comparable to films.
- **706 core:** in the six sections listed every year.
- **459 test films:** core films from the test years 2017–2022.
- **Not used:** 2012–13 (Wikipedia has no competition line-ups for those years); NEXT (missing 2016 and
  2018) and Documentary Premieres (missing 2016, 2017, 2021, 2022) outside the robustness check.

**Likely questions**
- *How do you know you matched the right film?* Three checks: no duplicate IDs, the director check
  above, and the IMDb year within one year of the festival for every match. The match method is
  recorded for every film in `data/film_imdb_match.csv`.
- *Were small foreign documentaries harder to match?* Yes. Through Wikidata alone, World Documentary
  matched 74% against 99% for US Dramatic. The director-checked fallback brought every section to 100%,
  so matching does not bias the final data. (This was a risk named in our original plan.)

---

## Slide 5 · The method: "Same day-one clues, two models, and a test that replays six Januaries." (Archit)

**On the slide:** the three ways of ranking (director fame, A, B), the list of clues, the walk-forward
grid (black = learn, red = bid on ten, then score) and the score definition.

**What to say:** all three methods rank the same films and take the top ten. A and B use the same 35
clues and the same model; only the goal differs. To be fair to January, we replay each year using only
earlier festivals.

**The detail behind it**

*The clues (35 features, all known in January of the festival year):*
- **Director's track record (8):** number of directors; number of earlier features; first feature or
  not; number of earlier shorts; log of the best earlier film's votes; mean log votes of earlier films;
  mean rating of earlier films; years since their first feature.
- **Cast's track record (6), for the top three billed actors:** how many were found; any cast at all;
  most earlier films among them; log of their best-known film's votes; mean log votes; mean rating.
- **The film (12):** runtime; documentary or not; ten genre flags (drama, comedy, biography, crime,
  mystery, horror, romance, thriller, history, music).
- **The festival's own bet (9):** a flag for each of the eight sections, plus "World section".
- **Rule that keeps it honest:** every "earlier film" has an IMDb year *before* the festival year, and a
  film is never its own earlier film. The build script refuses to write the data if either rule fails.
  All 29,514 earlier credits used are listed in `data/prior_credits.csv`.

*The three rankings:*
- **Director fame (baseline):** sort by `dir_max_votes`; ties broken by the cast's best earlier film,
  then by a fixed random order. Nothing is learned.
- **A · Audience model:** ridge regression predicting `log_votes_z` (log votes, standardised within the
  festival year).
- **B · Acclaim model:** ridge regression predicting `shrunk_rating`.
- **Why ridge:** a weighted sum of the clues, with the weights kept small (a penalty) so that a few
  hundred training films are enough. Its weights can be read and explained (slide 8). Gradient-boosted
  trees were run as a check on whether a more flexible model helps; they don't (slide 9).

*The test (walk-forward):*

| Predict | Train on | Training films |
|---|---|---|
| 2017 | 2014–2016 | 247 |
| 2018 | 2014–2017 | 331 |
| 2019 | 2014–2018 | 414 |
| 2020 | 2014–2019 | 497 |
| 2021 | 2014–2020 | 583 |
| 2022 | 2014–2021 | 642 |

The model is refitted from scratch for each test year. Its one setting (ridge's penalty strength,
`alpha`) is chosen inside each fold: train on all years but the last training year, check on that last
year, keep the setting with the lowest error, then refit on all training years. The test year is touched
only once, to score the ten picks.

*The score (gap closed):* see the appendix. 0% = a random ten, 100% = the best ten in hindsight.

**Likely questions**
- *Is this supervised or unsupervised?* Supervised regression: past films have known outcomes, the
  model learns clues → outcome, and we rank this year's films by the prediction.
- *Why not a random train/test split?* It would let the model learn from later festivals to predict
  earlier ones, which no buyer can do.
- *Why not a more complex model?* About 250–640 training films. Boosted trees were no better (slide 9),
  and the brief rewards a simple, well-tested method.

---

## Slide 6 · Our answer: "Read the cast for audience, buy documentaries for acclaim, and set the mix first." (Archit)

**On the slide:** top row, how we got here (706 films → 35 clues → models A and B → 6 Januaries,
scored 0–100%). Bottom row, what came out: **70%** (audience), **49%** (acclaim, simple rule),
**7 + 3** (both), each with the slides that show the evidence.

**What to say:** "Here is where the process lands; the next slides prove each part."
- **Audience, 70%:** the audience model closes 70% of the gap to the best possible ten, against 44% for
  director fame, and is ahead in all six years. The cast is the strongest clue.
- **Acclaim, 49%:** a one-line rule (documentaries first, ordered by the director's earlier ratings)
  closes 49% of the rating gap; our acclaim model closes 47%. The rule is enough.
- **Both, 7 + 3:** no list of ten wins both goals. Seven bids from A's list and three from B's is a
  little ahead of director fame on votes and well ahead on rating.

---

## Slide 7 · Result 1: "Both models beat director fame in all six test years, each on its own goal." (Archit)

**On the slide:** left, A (blue) against director fame (black), scored on votes, year by year; right,
B (violet) against director fame, scored on rating. Bottom: hit rates.

**The numbers**

| Gap closed | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Mean |
|---|---|---|---|---|---|---|---|
| Director fame, on votes | 43% | 57% | 61% | 37% | 35% | 32% | **44%** |
| **A, on votes** | 75% | 69% | 67% | 54% | 82% | 72% | **70%** |
| Director fame, on rating | −48% | 1% | −20% | −64% | −23% | −10% | **−27%** |
| **B, on rating** | 48% | 27% | 37% | 47% | 58% | 67% | **47%** |

- **Hit rate** (share of the ten picks that were truly in that year's top ten):
  - On votes: A 43%, director fame 25%, random 13%.
  - On rating: B 32%, director fame 12%, random 13%.
- **In everyday terms:** the median A pick ended up with about 27,500 IMDb votes, against 16,000 for
  director fame's picks. B's picks averaged a 7.2 rating, against 6.3.
- **Six wins in six:** if two methods were equally good, each year would be a coin flip, and six in a
  row would happen about once in 64.

**What to say:** this is the headline. It is not one good year: each model is ahead every year on its
own goal. Note that director fame is *worse than random* on rating (−27%): famous directors' Sundance
films tend to be mainstream dramas that rate average.

**Likely questions**
- *Isn't 2019 the weakest year for A?* Yes (67% vs 61%). We show every year, including the close ones.
- *Why not report a confidence interval?* We computed bootstrap intervals over the six years, but our
  own check showed they flag a difference between two *random* lists about 20% of the time instead of
  10% (see `tests/bootstrap_coverage.py`). Six years is too few for them, so we lead with years won.

---

## Slide 8 · Example, 2019: "January 2019: the ten bids each method would place" → "What happened: A found 5 of the year's ten most-voted films; B found 3 of the ten best-rated." (Archit, two clicks)

**On the slide:** three columns of ten films. Click one: the bids only, with tags for documentaries and
first features. Click two: today's votes or rating, with the films that were truly in the year's top ten
highlighted.

**Why 2019:** it was fixed as the example in `docs/AGENT_SPEC.md` before any results existed, so it is
not cherry-picked. It is actually one of A's closer years.

**The lists**

| # | Director fame | A · Audience | B · Acclaim |
|---|---|---|---|
| 1 | Velvet Buzzsaw ✓ | Velvet Buzzsaw ✓ | Cold Case Hammarskjöld ✓ |
| 2 | Official Secrets ✓ | Relive | The Edge of Democracy ✓ |
| 3 | Blinded by the Light | The Lodge ✓ | David Crosby: Remember My Name |
| 4 | Luce | Them That Follow | We Are Little Zombies |
| 5 | Photograph | Luce | Top End Wedding |
| 6 | The Lodge ✓ | Official Secrets ✓ | Pahokee |
| 7 | The Sunlit Night | The Report ✓ | Jawline |
| 8 | After the Wedding | Fighting with My Family ✓ | Sea of Shadows |
| 9 | Extremely Wicked, Shockingly Evil and Vile ✓ | The Hole in the Ground | Apollo 11 ✓ |
| 10 | Relive | Photograph | Where's My Roy Cohn? |
| **In the top ten** | **4** (by votes) | **5** (by votes) | **3** (by rating) |

✓ = truly in 2019's top ten on that list's own goal. A random ten would catch about 1.2.

- The year's ten most-voted films: *Extremely Wicked…*, *I Am Mother*, *Fighting with My Family*,
  *The Farewell*, *Velvet Buzzsaw*, *The Lodge*, *Official Secrets*, *The Report*, *The Boy Who Harnessed
  the Wind*, *Late Night*.
- The year's ten best-rated (shrunk): *Apollo 11*, *Honeyland*, *The Boy Who Harnessed the Wind*,
  *The Farewell*, *One Child Nation*, *American Factory*, *Knock Down the House*, *Official Secrets*,
  *Cold Case Hammarskjöld*, *The Edge of Democracy*.
- Nobody picked *The Farewell*, which was in both top tens. Worth saying: no method is magic.

---

## Slide 9 · Why the lists differ: "A learned that famous casts sell. B learned that documentaries rate well." (Archit)

**On the slide:** for each model, the six clues that move its prediction most (the change in prediction
for a one-standard-deviation change in the clue, averaged over the six training runs). Bottom: 92%,
0%, 1.

**The numbers**

| A: what raises predicted votes | Effect | B: what raises predicted rating | Effect |
|---|---|---|---|
| Cast's typical earlier votes | +0.28 | Cast's typical earlier votes | −0.16 |
| Horror | +0.17 | Longer runtime | +0.14 |
| Longer runtime | +0.15 | Documentary | +0.11 |
| Cast's best-known film | +0.15 | Midnight section | −0.10 |
| Director's typical earlier votes | +0.14 | Cast's best-known film | +0.07 |
| Director's best-known film | +0.14 | Cast's number of earlier films | −0.05 |

- **92%** of B's picks were documentaries; **0%** of A's; 15% of director fame's.
- In six years and 60 picks each, A and B chose the **same film once**. A kept on average 4 of
  director fame's ten.
- **The story:** A is "who's in it"; famous casts and genre films (horror, Midnight) draw votes. B
  is mostly "is it a documentary, and is it long"; famous casts pull a rating *down* (mainstream fare
  rates average).
- Director fame matters to A too (+0.14), but less than the cast. That is the evidence behind the
  title.

**Likely questions**
- *Isn't B just a documentary detector?* Largely, yes, and we say so on the next slide.
- *Is "cast fame" really known in January?* The cast list is known; the earlier films' vote counts are
  today's, a small leak we list on slide 13.

---

## Slide 10 · Simple rules: "For audience the model earns its keep. For acclaim, a one-line rule is enough." (Neeti)

**On the slide:** bars for each method on each goal, and two verdicts.

**The numbers (gap closed, mean of six years)**

| Scored on votes | | Scored on rating | |
|---|---|---|---|
| **A · audience model (ridge)** | **70%** | Rule: documentaries by well-rated directors | **49%** |
| A, boosted trees | 65% | **B · acclaim model (ridge)** | **47%** |
| Director fame | 44% | B, boosted trees | 38% |
| Rule: Premieres first | 38% | Director fame | −27% |

- **Audience:** A beat director fame and "Premieres first" in all 6 years. The model adds something a
  simple rule doesn't.
- **Acclaim:** B beat the documentary rule in only 2 of 6 years. A one-line rule does the job.
- **Boosted trees:** no better than ridge (A ridge ahead in 3 of 6 years, B ridge in 5 of 6). A more
  flexible model adds nothing with this much data.

**What to say:** this answers the brief's guiding question, "could a simple rule achieve much of your
result?", honestly in both directions. Being open about where the model isn't needed is a strength.

**The rules, exactly**
- *Premieres first:* Premieres films ranked first (by director fame), then everything else by director
  fame. It is the festival's own bet on star power.
- *Documentaries by well-rated directors:* documentaries first, ordered by the director's mean earlier
  rating (debuts last), then the rest the same way.

---

## Slide 11 · The decision: "No ten wins both goals, so decide the mix before the festival." (Neeti)

**On the slide:** every way of splitting the ten bids between A's list and B's list (from "all ten from
A" to "all ten from B"), plotted by votes gap closed (across) and rating gap closed (up). Director fame
is the open circle. The shaded area is "ahead of director fame on both". Right: three decision tiles.

**The numbers (mean of six years)**

| Bids from A + B | On votes | On rating |
|---|---|---|
| 10 + 0 | 70% | −27% |
| 9 + 1 | 64% | −18% |
| 8 + 2 | 59% | −8% |
| **7 + 3** | **48%** | **0%** |
| 6 + 4 | 36% | 3% |
| 5 + 5 | 23% | 5% |
| 3 + 7 | 9% | 25% |
| 0 + 10 | −27% | 47% |
| *Director fame* | *44%* | *−27%* |

- Even the best possible ten by votes, picked in hindsight, closes only 32% of the rating gap; the best
  ten by rating closes 58% of the votes gap. The goals genuinely pull apart.
- **The guide for the team:**
  - Want audience → bid on A's ten.
  - Want acclaim → bid on documentaries by well-rated directors.
  - Want both → 7 from A + 3 from B: a little ahead of director fame on votes (48% vs 44%), well ahead
    on rating (0% vs −27%).

**Be clear:** the splits were worked out *after* the main results, so present them as a guide, not a
tested result. All eleven splits are shown, so nothing is hidden. The brief asks for no recommendation;
this is a decision aid, not a verdict.

---

## Slide 12 · Robustness: "The answer survives every change to the setup we tried." (Neeti)

**The numbers (gap closed)**

| Variant | A on votes | Fame on votes | B on rating | Fame on rating |
|---|---|---|---|---|
| Main result, six test years | 70% | 44% | 47% | −27% |
| In-person years only (no 2021–22) | 66% | 50% | 40% | −33% |
| All sections (adds NEXT, Doc Premieres) | 73% | 43% | 50% | −22% |
| Weaker rating adjustment (m = 250) | — | — | 54% | −28% |
| Stronger rating adjustment (m = 4,000) | — | — | 37% | −25% |

- **In-person years:** 2021–22 were online, smaller festivals. Without them, each model still wins all
  four remaining years on its own goal.
- **All sections:** A keeps about 9 of its 10 picks; B about 6 (NEXT and Doc Premieres add more
  documentaries). Both still win all six years.
- **Rating adjustment:** B, retrained on either version, keeps about 9 of its 10 picks and still wins all
  six years. "—" means the variant doesn't change that number.

---

## Slide 13 · Limits: "Six things this evidence cannot tell an acquisitions team." (Neeti)

1. **Votes aren't views.** IMDb votes stand in for what a streamer earns; we can't see streaming data.
2. **Marketing shapes outcomes.** A film that was bought and promoted gets more votes. We predict what
   happened, not what our bid would have caused.
3. **Price is unseen.** The best list may also be the most expensive; we can't measure value for money.
4. **Votes are today's.** Earlier films' vote counts are from November 2026, not January of the festival
   year; an earlier film may have grown because of this one. Training outcomes are also today's. So we
   test the decision *rule*, not a perfect reconstruction of January (the brief allows this).
5. **Six years is short.** One film can be a third of a year's votes (36% in 2021). We count years won;
   a bootstrap interval would look surer than it is.
6. **Acclaim ≈ documentary.** Much of the A-versus-B difference is fiction versus documentary.

Also: 2012–13 missing; 2021–22 online and smaller (checked on slide 12); "top three cast" is IMDb's
order, which sometimes leaves out a known actor (Tzi Ma isn't listed for *The Farewell*).

---

## Slide 14 · Recommendation (Neeti)

1. **Bid on the cast, not the director.** Audience model 70% vs director fame 44%; ahead in all six years.
2. **For acclaim, buy documentaries.** A one-line rule (49%) matched the model (47%).
3. **Decide the mix first.** No ten wins both. 7 from A + 3 from B: a little ahead of director fame on
   votes, well ahead on rating.

**Still untackled:** what each film costs, real streaming views, and how much marketing made the winners.
**Next steps if we continued:** snapshot IMDb each January to remove the "today's votes" leak; add
sale prices where public; build separate fiction and documentary lists.

---

# Appendix: technical detail

## A. Pipeline (run in this order)

| # | Script | Reads | Writes |
|---|---|---|---|
| 1 | `scripts/download_imdb.py` | datasets.imdbws.com | `data/raw/imdb/*.tsv.gz`, `SNAPSHOT_DATE.txt` |
| 2 | `scripts/fetch_wikipedia.py` | Wikipedia API | `data/raw/wikipedia/<year>.json` |
| 3 | `scripts/build_lineups.py` | cached Wikipedia pages | `data/lineups.csv` (841 films) |
| 4 | `scripts/fetch_wikidata_ids.py` | lineups, Wikidata API | `data/raw/wikidata_imdb.csv` |
| 5 | `scripts/match_imdb.py` | lineups, Wikidata IDs, `data/manual_matches.csv`, IMDb | `data/film_imdb_match.csv` |
| 6 | `scripts/build_analysis.py` | match table, IMDb | `data/analysis.csv` (836 films), `data/prior_credits.csv` |
| 7 | `scripts/run_models.py` (Archit) | `data/analysis.csv` | `results/predictions*.csv`, `coefficients.csv`, `tuning.csv` |
| 8 | `scripts/evaluate.py` (Neeti) | predictions + analysis | `results/metrics_*.csv`, `tradeoff.csv`, `robustness.csv`, shortlists, charts |
| 9 | `deck/build_deck.py` | analysis + results | `deck/sundance.html` |

Column names live in one place, `scripts/columns.py`. The full rules for training and evaluation are in
`docs/AGENT_SPEC.md`; the table structure is in `docs/data_model.md`.

## B. The two outcomes

- **Popularity (`log_votes_z`):** `log(1 + votes)`, then z-scored within each festival year using that
  year's core films. Older films have had longer to collect votes; standardising per year removes that,
  and doesn't change any ranking within a year.
- **Quality (`shrunk_rating`):** `(v × R + m × C) / (v + m)`, where v = votes, R = rating, C = 6.63 (the
  mean rating of core films) and m = 1,000. Example: *The Cost of Silence* has 20 votes at 9.2, which
  counts as 6.7; *Whiplash* has 1.19 million votes at 8.5 and stays 8.5. 24% of core films have under
  1,000 votes, which is why this matters. m = 250 and m = 4,000 are tested on slide 12.
- The two outcomes are almost unrelated across films (correlation 0.10), which is why A and B pick
  such different lists.

## C. Early signals in the data (core films)

| Clue | Correlation with popularity | with quality |
|---|---|---|
| Cast's typical earlier votes | +0.60 | −0.35 |
| Premieres section | +0.36 | −0.05 |
| Director's best earlier film | +0.23 | −0.02 |
| Documentary | −0.52 | +0.38 |

Other facts: 31% of core films are by first-time feature directors; 36% are documentaries; 71% have a
billed cast on IMDb (most documentaries don't). Median votes: 4,266. Mean rating: 6.63.

## D. Training details

- One scikit-learn pipeline per model, fitted on training rows only: drop columns constant in the
  training data; fill the two columns that can be missing (`dir_mean_rating`, `cast_mean_rating`) with
  the training median plus a "was missing" flag; standardise; fit.
- Ridge penalty grid: 0.1, 1, 3, 10, 30, 100, 300. Chosen per fold (e.g. 3 for 2017, 300 for 2020 and
  2021 on A).
- Boosted trees (HistGradientBoostingRegressor): depth 2–3, learning rate 0.03–0.1, 100–300 trees,
  at least 20 films per leaf.
- Checks the code enforces: no film appears in both training and test; nothing from the test year or
  later is used; no outcome is an input; exactly ten picks per year and method; random seed fixed. The
  models reproduce exactly when re-run.

## E. Evaluation details

For each test year T, each method, and each outcome y (votes or rating), over the core films of T:

- **Mean outcome** = mean of y over the ten picks.
- **Random** = mean of y over all of that year's films (the exact expected value of a random ten).
- **Best** = mean of y over the year's actual top ten by y.
- **Gap closed** = (mean outcome − random) ÷ (best − random). 0 = random, 1 = best possible.
- **Hit rate** = how many of the ten picks are in the year's top ten by y, divided by 10. Random ≈ 10 ÷
  number of films (12–17%).
- **Years won** = number of test years in which a method's gap closed beats another's.
- Bootstrap intervals over years were computed (`results/metrics_summary.csv`) but are optimistic with
  six years (`tests/bootstrap_coverage.py`), so the slides use years won.
- All of this is tested in `tests/test_evaluate.py` (25 tests, all passing).

## F. Matching the brief

| The brief asks | Where |
|---|---|
| Establish the decision (organisation, opportunities, K, what good looks like) | Slides 1–2 |
| Real data, what a row is, an approach that fits and why | Slides 4–5 |
| Evaluate on evidence not used to fit; a meaningful baseline; only information available at the time | Slides 3, 5, 7 |
| What the evaluation establishes and what it can't | Slides 12–13 |
| Two approaches, how the shortlists differ and why | Slides 8–10 |
| Could a simple rule do it? | Slides 3 and 10 |
| Public data, documented; dataset and script that reproduce the results | `data/`, `scripts/`, this appendix (README still to write) |

## G. Where to find answers in Q&A

`docs/QA.md` has prepared answers to ~25 likely questions, organised by the brief's four guiding
questions, with an owner and a backup for each. Read all of it: anyone can be asked about any part.
