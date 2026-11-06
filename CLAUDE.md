# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this is

Kaggle competition (ISYE 7406): flag fraudulent card transactions in
`fraudTest.csv`. Submissions are hard 0/1 labels. Current public LB **155,815**
(2nd of ~11 teams; max possible ≈157,185).

```
Total Utility = 50·TP − 100·FN − 5·FP
```

A missed fraud costs **20× a false alarm**. Optimise this, never accuracy or AUC.
Report utility per fraud (max +50, all-zeros −100) so folds of different sizes
are comparable.

## Commands

```bash
python train.py             # stage 1, ~45 min -> work/p_test.npy
python predict_window.py    # stage 2, ~1 min  -> subs/sub05_window_lgb.csv
python work/leak_audit.py   # proves no feature uses future information
python work/s8_window.py    # fold-validate the window model (the key experiment)
```

Data goes in `data/` or `transaction-fraud-detection/`; both are found
automatically by `work/common.py`. Everything resolves paths from the script
location, so any working directory is fine.

## Hard-won facts — do not rediscover these

1. **`fraudTest.csv` was corrupted by Excel.** `cc_num` is scientific notation
   in 99.4% of rows; timestamps lost their seconds. Rebuild the card key from
   `(first, last, street)` (1:1 with `cc_num` across all 1,099 cards) and use
   `unix_time`, which is exact in both files. Handled in `work/prep.py`.

2. **Never use raw `hour` or `month` as a primary signal.** Legit traffic
   occupies a ~12h block that rotates across the timeline while fraud's hour
   profile is fixed in UTC. Calendar features do not transfer between folds —
   this took the first baseline to −34 utility per fraud. Use
   `work/prior.py` instead.

3. **Each card is compromised exactly once, and the window is 100% pure.**
   Verified on all 1,087 compromised training cards, zero exceptions: frauds are
   contiguous in the card's transaction *sequence*, and no legitimate
   transaction falls between a card's first and last fraud. This is the single
   most valuable fact in the repo.

4. **Test fraud prevalence is ~3× training.** Train 0.755%, test ~2.23%
   (~10,479 frauds). Every fold is built from training data, so **no fold can
   reveal this**. Setting the flag count from a validation *rate* capped recall
   at 49% and scored **−89,815**. If you need a count, derive it from the
   dead-hour estimate (unlabeled) — see `report.md` §4.

5. **Per-card target encoding is anti-predictive.** Compromise windows are
   disjoint across time periods, so "this card was fraudy in train" is actively
   misleading in validation.

## Conventions

- **Validate on both folds.** Fold A (train 2024, validate H1-2025) and Fold B
  (train H1-2024, validate H2-2024). **Fold B is the honest one** — it crosses a
  regime rotation like the real test. An improvement counts only if it beats the
  incumbent on *both* by more than 2× seed noise (0.18 Fold A / 0.29 Fold B).
- **Log every experiment** to `experiments.csv`, every submission to
  `submissions.csv`.
- **Never overwrite a submission file.** New ones go to `subs/subNN_<name>.csv`.
  Validate with `work/submit.py` before writing: 469,843 rows, `ID,is_fraud`,
  integer 0/1, no NaNs, IDs matching `fraudTest.csv` in set *and* order.
- **Features must be past-only**, and `work/leak_audit.py` must still pass —
  it recomputes every feature on a time-truncated prefix and requires identical
  values. The one deliberate exception is transductive use of *unlabeled*
  timestamps (concurrent hour share, window search), which is legitimate here
  and applied identically to train, validation and test.
- Ask before submitting. The limit is shared across the team.

## Do not overfit the public leaderboard

Public is 30% of test; the private 70% decides the grade. Prefer quantities
derived from training labels or unlabeled structure over anything tuned on a
score. The window model is preferred partly *because* it has no tuned
threshold — sweeping its accept score over the full range changes the flag count
only from 11,100 to 10,894, whereas the old top-k cut-off swung the projected
score by 117,000 points between plausible values.

When choosing the final two submissions, rank by fold CV and structural
soundness, not public rank.
