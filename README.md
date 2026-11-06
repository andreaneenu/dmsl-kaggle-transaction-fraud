# Transaction Fraud Detection — ISYE 7406

**Public LB: 155,815 — 2nd place** (leader 156,465, theoretical max ≈157,185).
That is **99.13%** of the maximum achievable score.

LightGBM + per-card compromise-window segmentation. No neural networks.

| metric (test, inferred from LB) | value |
|---|---|
| recall | 99.886% |
| precision | 94.957% |
| flagged | 11,023 of 469,843 |
| frauds missed | ~12 |

---

## Quick start (fresh clone)

**The repository does not contain the data.** The two competition CSVs are
~475 MB and are not redistributed here, so a clone will not run until you add
them. Nothing else is missing — every other input is generated.

```bash
git clone <this repo> && cd dmsl_kaggle
pip install -r requirements.txt
```

**Download `fraudTrain.csv` and `fraudTest.csv` from the competition's Data tab
on Kaggle and put both in `data/`.** (If you already have them in a folder
called `transaction-fraud-detection/`, that is found automatically too.)

```bash
python check_setup.py       # verifies packages + data BEFORE a 45-minute run
python train.py             # stage 1, ~45 min -> work/p_test.npy
python predict_window.py    # stage 2, ~1 min  -> subs/sub05_window_lgb.csv
```

`check_setup.py` confirms you have the right files — row counts (1,402,996 /
469,843), column counts, which file has `is_fraud`, and that `fraudTest.csv`
shows the expected Excel corruption. It exits non-zero and names what is wrong,
so run it first.

### What you need and what gets built

| | size | where from |
|---|---|---|
| `data/fraudTrain.csv` | ~360 MB | **you download it** (Kaggle Data tab) |
| `data/fraudTest.csv` | ~115 MB | **you download it** |
| `work/raw.parquet` | 166 MB | built by `train.py` |
| `work/base.parquet` | 44 MB | built by `train.py` |
| `work/feat.parquet` | 307 MB | built by `train.py` |
| `work/p_test.npy` | 3.7 MB | built by `train.py` |

Delete anything in `work/` to force a rebuild. All of it is gitignored.

### Requirements

- **Python 3.10+** (developed on 3.14)
- **~6 GB RAM** — the feature frame is 1.87M rows × 99 columns
- **~1.5 GB free disk** for data plus caches
- ~45 min on 8 cores for `train.py`; `predict_window.py` is about a minute

Both scripts resolve paths from their own location, so you can run them from any
working directory.

---

## Which files produce the current submission

**These are the ones that matter.** Everything else is history or exploration.

```
check_setup.py            verify packages + data before running anything
train.py                  STAGE 1  per-transaction LightGBM -> work/p_test.npy
predict_window.py         STAGE 2  window segmentation      -> subs/sub05_window_lgb.csv
work/
  prep.py       loads the CSVs and REBUILDS THE CARD KEY (test cc_num is corrupt)
  feats.py      per-card behavioural + traffic-regime features (99 columns)
  prior.py      regime-invariant hour prior  <- top feature, 25.6% of model gain
  window.py     STAGE 2 core: per-card compromise-window search
  groups.py     feature-group lists
  common.py     utility metric, time-based folds, path resolution
  submit.py     submission writer + hard format validator
```

### Auditing the submission (for reviewers)

```
work/audit_overfit.py lists every constant in the 9 files above with its
                      provenance, proves the two leaderboard-derived constants
                      never reach the submission, and measures how sensitive
                      the output is to the one remaining tunable
work/leak_audit.py    proves no feature uses future information
work/s8_window.py     fold validation of the window model   <- the key experiment
work/s9_diag.py       separates card-error from window-error
work/harness.py       fold-running helper used by the older experiments
```

### History (safe to ignore)

`work/recon*.py`, `work/dbg*.py`, `work/s2`–`s7`, `work/s10_test_window.py`
(superseded by `predict_window.py`). Kept so the reasoning in `report.md` can be
re-run and checked.

---

## Submissions

| # | file | flags | Fold A | Fold B | public LB |
|---|---|---|---|---|---|
| 1 | `subs/sub01_lgb_card_k5168.csv` | 5,168 | 47.50 | 39.28 | **−89,815** |
| 2 | `subs/sub02_lgb_prior_k15000.csv` | 15,000 | 48.00 | 41.24 | not submitted |
| 3 | `subs/sub03_lgb_prior_k20000.csv` | 20,000 | 48.00 | 41.24 | not submitted |
| 4 | `subs/sub04_lgb_prior_k32000.csv` | 32,000 | 48.00 | 41.24 | 123,760 |
| **5** | **`subs/sub05_window_lgb.csv`** | **11,023** | **49.35** | **48.31** | **155,815** |

Fold columns are utility per fraud (max +50, all-zeros −100). `submissions.csv`
holds the full log; `report.md` explains how each one came about, including why
the first scored negative.

---

## The metric

```
Total Utility = 50·TP − 100·FN − 5·FP
```

A missed fraud costs **20×** a false alarm. That asymmetry drives every decision
here — when in doubt, flag. Submissions are hard 0/1 labels, not probabilities.

## Validation

Time-based, two folds (`work/common.py`):

- **Fold A** — train 2024-01→12, validate 2025-01→06
- **Fold B** — train 2024-01→06, validate 2024-07→12

**Fold B is the honest one.** It crosses a traffic-regime rotation exactly as the
real test does; Fold A sits inside a single regime and reads optimistically.

One caveat that cost us a submission: both folds run at the *training* fraud rate
of 0.755%, while the test set runs at ~2.23%. **No fold can show you that.** See
`report.md` §4.

---

## Three things you must know before changing anything

**1. `fraudTest.csv` went through Excel.** `cc_num` is mangled into scientific
notation (`3.59623E+15`) in 466,881 of 469,843 rows, and the timestamps lost
their seconds. Both are recoverable: `(first, last, street)` is 1:1 with `cc_num`
across all 1,099 cards, and `unix_time` is exact in both files. `prep.py` does
this. Without it, no per-card feature works at all.

**2. Legit traffic rotates through the clock; fraud does not.** Fraud's
hour-of-day profile is fixed in UTC in every one of the 18 training months, while
legitimate traffic occupies a ~12-hour block that moves. In 2024-01, hours 12–23
hold 328 transactions and **all 328 are fraud**. So raw `hour` and `month` are
regime-dependent and actively harmful — they sent the first baseline to −34
utility per fraud. `prior.py` is the fix.

**3. Fraud comes in one pure burst per card.** Across all 1,087 compromised
training cards, with zero exceptions: each card is compromised exactly once, the
frauds are contiguous in that card's transaction *sequence*, and **no legitimate
transaction ever falls between a card's first and last fraud**. This is why
stage 2 exists and why it beats transaction-level ranking by a wide margin.

---

## Ideas not yet tried

- **Window boundary modelling** — the remaining 556 false positives are all
  edge over-extension (our windows average 10.22 transactions, true mean 9.75).
  Inter-arrival gaps are highly diagnostic: 2,666 s inside a burst vs 48,036 s
  entering one. Worth ~+400–800 public. **This is the best next move.**
- Ensemble (XGBoost / CatBoost) for sharper per-transaction scores.
- Optuna tuning — never run; parameters are hand-set.

Only ~1,374 public points remain in total, so expectations should be modest.
