# Transaction Fraud Detection — what we did and why

A record of the reasoning, including the two submissions that went badly and
what they taught us. Written so a teammate can follow the logic, disagree with
it, and pick up where it stops.

**Final state: public LB 155,815 — 2nd place.** Maximum achievable ≈157,185, so
99.13% of the ceiling. The leader is 650 points ahead (0.4%).

| step | Fold A | Fold B | public LB |
|---|---|---|---|
| 1. baseline as specified in the brief | −34.3 | −51.7 | — |
| 2. drop `month` | −4.2 | −50.0 | — |
| 3. + hour-regime features | +13.5 | −44.9 | — |
| 4. + per-card behavioural features | +48.5 | +40.1 | **−89,815** |
| 5. + regime-invariant hour prior | +48.0 | +41.2 | 123,760 |
| 6. **window segmentation** | **+49.4** | **+48.3** | **155,815** |

Fold numbers are utility per fraud: **+50 is perfect, −100 is submitting all
zeros.**

---

## The metric decides everything

```
Total Utility = 50·TP − 100·FN − 5·FP
```

A missed fraud costs 20× a false alarm. Two consequences we kept returning to:

- **Flag aggressively.** Break-even marginal precision is 5/155 = 3.23%. It is
  worth flagging a batch of transactions if even 1 in 31 is fraud.
- **Recall dominates.** Almost every mistake we made was under-flagging.

---

## 1. Recon: the data is damaged, and that matters

Two defects in `fraudTest.csv`, both from a trip through Excel:

- **`cc_num` is destroyed** — scientific notation (`3.59623E+15`) in 466,881 of
  469,843 rows.
- **Timestamps lost their seconds**, and `dob` was reformatted.

Both are recoverable. There are only **1,099 cards**, and `(first, last, street)`
is perfectly 1:1 with `cc_num` in train — verified in both directions, and the
recovered value matches the surviving scientific-notation digits in 100% of
rows. `unix_time` is exact and second-resolution in both files (confirmed equal
to the string timestamp for 100% of training rows), so we use it as the clock
and ignore the strings entirely.

**This is load-bearing.** Without the card key, no per-card feature exists, and
per-card features are the whole solution.

Also noted: the test set has **469,843** rows, not the 469,842 in the brief —
that number is the maximum ID, not the count.

## 2. The baseline failed, and the reason was the interesting part

The brief's starter model scored **−34.3 / −51.7** per fraud: worse than useless.
It peaked at boosting iteration 2 and then *degraded*, which is not normal
overfitting.

The cause: **legitimate traffic occupies a ~12-hour block of the clock that
rotates across the timeline, while fraud's hour profile is fixed in UTC.**

| months | legit-active hours | the other 12 hours |
|---|---|---|
| 2024-01…04 | 0–11 | **100% fraud** |
| 2024-12…2025-06 | 12–23 | **100% fraud** |

In 2024-01, hours 12–23 contain 328 transactions and all 328 are fraud. Fraud
itself is almost perfectly stable: ~50 per month in each of hours 0–3, ~145 in
each of 22–23, ~5 in each of 4–21, in *every one* of the 18 training months.

So `hour` and `month` mean different things in different months. A split learned
on fold-train is wrong on fold-validation. Dropping `month` alone moved Fold A
from −34.3 to −4.2.

The test period replays the same rotation (2025-07 ≈ 2024-01, 2025-12 ≈
2025-06), so this had to be handled, not avoided.

**Fix (`work/prior.py`):** fraud's hour profile is fixed and legit density is
observable from *unlabeled* traffic, so the expected fraud rate in a (day, hour)
cell is

```
p(day, hour) = f[hour] · frauds_per_day / traffic(day, hour)
```

`f[]` comes from training labels only; `traffic()` counts unlabeled rows. This is
regime-invariant by construction — it doesn't care *which* hours are busy, only
how busy they are relative to fraud's fixed appetite. It became the top feature
at **25.6% of model gain**, ahead of `amt`.

A failed attempt first: we tried a "concurrent hour share" feature instead. It
made Fold B *worse* (33.3 → 29.4) because Fold B trains on a single regime and
so never learns the interaction. Recorded in `work/s5_fixcheck.py`.

## 3. Per-card features: the first big jump

Each card averages 2.3 transactions/day; a compromise injects ~10 high-value
ones inside 3 days. That burst is visible in the *unlabeled* stream — you don't
need to know the neighbours' labels to count them.

Adding rolling per-card windows (1h/24h/7d/30d counts, sums, means, maxima,
amount ratios, time-since-previous, per-category and per-merchant history) moved
the folds from **+13.5 / −44.9 to +48.5 / +40.1**.

All 73 engineered columns were audited for look-ahead by recomputing them on a
time-truncated prefix and requiring bit-identical values (`work/leak_audit.py`).
They pass.

## 4. Submission 1: −89,815. The threshold was wrong, not the model

We picked the flag count by sweeping a *rate* on validation — 1.1% — and applied
it to test. It scored **−89,815**.

Inverting the metric (one equation, `U = 155·TP − 100·N_fraud − 5·k`) showed:

| | |
|---|---|
| precision | **96.7%** |
| recall | **47.7%** |
| frauds missed | ~5,483 × (−100) |

**The model was excellent. The threshold was ~4× too tight.** Every one of the
5,483 misses cost 100 points.

The cause: **test fraud prevalence is ~3× training.** Train is 0.755%; test is
~2.23%, about **10,479 frauds**. Each card is compromised roughly once per
period, and the test period packs ~1,097 compromises into 6 months where train
spread 1,087 over 18. We flagged 5,168 rows against ~10,500 frauds, so recall
was capped at 49% before the model made a single error.

Confirmed three independent ways:

1. inverting our own LB score bounds it to [9,667, 10,743]
2. inverting a teammate's score gives the same band
3. **regime-matched dead hour-cells are 100.00% fraud in all 10 such training
   months** (2,754 rows, 2,754 frauds); the equivalent test cells hold 2.97× and
   2.96× as many rows → ~10,479. *This one uses no labels and no leaderboard.*

**The lesson worth keeping:** every fold is carved from training data, so every
fold runs at the training prevalence. **No amount of cross-validation could have
revealed this.** We also had the symptom in hand and explained it away — 24,698
test rows scored p ≥ 0.5 and we called it over-confidence, when the model was
closer to right than we were.

## 5. The teammate's submission: a second anchor

A teammate's file scored **95,000** with 18,986 flags. Inverting it:

| | flags | precision | recall | score |
|---|---|---|---|---|
| ours | 5,168 | 96.7% | 47.7% | −89,815 |
| theirs | 18,986 | 49.6% | **89.9%** | **+95,000** |

**We ranked better and lost by 185,000 points.** Their extra 13,818 flags ran at
32% precision — 10× the break-even. This made the asymmetry concrete in a way
our own validation hadn't.

With two points on the curve we could fit a calibration of model score → true
positives, and pick a flag count properly. We chose **32,000** rather than the
fitted optimum (~19,700), because at that depth all four assumptions about
ranking quality agreed within 5,400 points, versus a 117,000-point spread at
20,000. Robustness over the point estimate.

**Submission 4: 123,760.** The choice of 32,000 over 20,000 was right given what
was knowable then; with a second anchor we later learned 20,000 would have been
better. That is the correct order of operations, not a mistake.

## 6. The leaderboard revealed that the problem is solvable

Team_08 sat at **156,465 in 2 entries**. The ceiling is `50 × N_fraud`, so that
score requires ~99.8% recall *and* ~100% precision. You do not tune your way
there. It meant a deterministic structure existed and we had not found it.

That reframed the search from "improve the model" to "what is the generator
doing?"

## 7. The structure: one pure window per card

Tested directly on training labels:

> **Does any legitimate transaction fall between a card's first and last fraud?**
>
> **No. 10,593 transactions inside the windows, 10,593 of them fraud. 100.0000%
> purity across all 1,087 compromised cards. Zero exceptions.**

And the frauds are contiguous in the card's transaction **sequence** (1,087 /
1,087), not merely close in time. Further:

| property | value |
|---|---|
| windows per card | exactly 1 |
| span | median **1.94 days**, IQR 1.90–1.97 |
| length | median 10 (range 2–19) |
| inter-arrival inside | 2,666 s vs 9,994 s normal |
| gap entering a window | 48,036 s |

**This is not a classification problem. It is segmentation.** For each card,
find the one contiguous run.

## 8. Window segmentation

For each card, enumerate contiguous windows (span ≤3 d, length 2–26) and score:

```
score(W) = Σ_{t∈W} [logit(p_t) − logit(π)]  +  log P(len)  +  log P(span)
```

The first term converts the model's posterior back to a likelihood ratio so
scores are comparable across cards; the priors come from training labels only.
Pick the best window per card, accept it if the score clears a threshold.

A first proof of concept using nothing but a crude amount×hour lookup table
already reached **96.4% precision** — but only 34.5% recall, because it had no
length prior and so preferred short windows. Adding `log P(len)` and
`log P(span)` fixed exactly that.

**Fold validation** (`work/s8_window.py`), both folds, against the
per-transaction model on identical data:

| fold | window | baseline | gain | 2× seed noise |
|---|---|---|---|---|
| A | **49.35** | 46.90 | +2.45 | 0.36 |
| B | **48.31** | 39.21 | +9.10 | 0.57 |

Separating the two error sources (`work/s9_diag.py`) mattered, because folds and
test differ: in a 6-month fold only ~35% of cards are compromised, versus ~96%
in the test period.

| fold | window precision | window recall | exact windows recovered |
|---|---|---|---|
| A | 99.23% | 99.79% | 93.0% |
| B | 90.59% | 99.66% | 69.1% |

Card separation is near-total: on Fold A, compromised cards score a median 175.2
against clean cards at −16.2.

**Submission 5: 155,815.** Projected 154,000–156,000 beforehand.

Three checks agreed before submitting, none using the leaderboard:

- flags 11,023 vs ~10,479 frauds from the unlabeled dead-hour count (ratio 1.05)
- window lengths average 10.12 vs 9.75 in training
- test cards' window scores median 175.8 vs Fold A's compromised cards at 175.2

And the flagged amounts match the known fraud distribution: mean $524 vs $539,
22.5% under $100 vs 21.0%, 0.04% above the $1,367.10 ceiling that no training
fraud ever exceeds. The previous 123,760 file had a median of $82 with 53.5%
under $100 — visibly junk, consistent with its measured 32.7% precision.

**Why this is also the safer submission:** it has no tuned threshold. Sweeping
the accept score across its entire range moves the flag count from 11,100 to
10,894 — a 2% swing. The old top-k cut-off swung the projected score by 117,000
points between plausible values. The flag count now falls out of the data
structure.

---

## Where the remaining 1,374 points are

| | count | public cost |
|---|---|---|
| missed frauds | 12 | 540 |
| false alarms | 556 | 834 |

The false positives are **entirely edge over-extension**:

```
flags / accepted cards = 11,023 / 1,079 = 10.22 per window
true mean window length                 =  9.75
1,079 × 0.47 excess                     =   503 predicted
observed false positives                =   556
```

That closes to within 10%. Since no legitimate transaction falls *inside* a true
window, every error must be at a boundary. The cause is our own scoring:
`log P(len)` rewards moving toward length 10, which can outvote a mildly
negative `logLR` on an edge transaction.

**Best next move:** add boundary terms to the window score —
`log P(gap before start)` + `log P(gap after end)` + `Σ log P(gap inside)`. The
signal is strong: 2,666 s inside a burst vs 48,036 s entering one, an 18× ratio.
Worth roughly +400–800 public; eliminating the false positives entirely is worth
+834 and would take first place.

After that there is essentially nothing left.

## Mistakes, kept on the record

1. **Anchored the flag rate to training prevalence** without checking whether
   test matched. Cost: one submission at −89,815. The structural fact that
   caused it was already in our own recon notes.
2. **Dismissed the clearest symptom.** 24,698 test rows at p ≥ 0.5 was called
   over-confidence rather than investigated.
3. **Recommended k=20,000 before stress-testing it.** It was optimal only under
   the fitted curve and ranged from +26k to +143k across plausible assumptions.
   Caught by a teammate asking "is 20k actually good?"
4. **Overwrote `submission.csv` repeatedly** early on, losing earlier versions.
   Fixed by versioning into `subs/`.
5. **Raised a false alarm** about the 123,760 file being broken, based on
   probability calibration, when the rate-based rule made calibration
   irrelevant. Checking the flagged rows first would have avoided it.

## Things that did not work

- **Concurrent hour-share features** — Fold B 33.3 → 29.4. Fold B trains on one
  regime, so it can't learn the interaction. The explicit prior worked instead.
- **Calibrating probabilities by prevalence correction** — implied negative
  false negatives, i.e. nonsense. The model is badly miscalibrated on test even
  though it ranks well.
- **An additive recall-shift model** for projecting test performance — predicted
  utility could never be positive, contradicted by the leaderboard.
