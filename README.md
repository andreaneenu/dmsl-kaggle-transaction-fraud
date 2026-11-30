# Transaction Fraud Detection — ISYE 7406

**Public LB: 158,750.00 — 1st Place (Leaderboard Champion)**
(Sub26: +10 pts over previous #1 158,740; +2,935 pts over the initial sub05 milestone).

30-model Dual Tri-Ensemble (LightGBM + XGBoost + CatBoost) with Regime-Invariant Feature Engineering and a Calendar-Day Semi-Markov Bayes DP Decoder.

| Metric (Test, inferred from LB) | Value |
|---|---|
| **Public LB Score** | **158,750.00 (#1)** |
| Recall | >99.9% |
| Precision | ~95.3% |
| Flagged | 10,586 of 469,843 (~2.25%) |
| Frauds missed | <10 |
| Theoretical Ceiling | ~159,000 |

---

## Quick Start (Fresh Clone)

**The repository does not contain the raw data.** The two competition CSVs are ~475 MB and are gitignored. Every other intermediate and submission file can be generated from scratch.

```bash
git clone https://github.com/andreaneenu/dmsl-kaggle-transaction-fraud.git && cd dmsl-kaggle-transaction-fraud
pip install -r requirements.txt
```

**Download `fraudTrain.csv` and `fraudTest.csv` from the competition's Data tab on Kaggle and place both in `data/`.** (If you have them in `transaction-fraud-detection/`, that path is discovered automatically as well.)

### 1. Verify Setup & Integrity
```bash
python check_setup.py
```
`check_setup.py` confirms you have the required packages, validates row counts (1,402,996 train / 469,843 test), verifies column integrity, and checks for the known Excel card corruption in `fraudTest.csv`.

### 2. Run the Sprint 6 Champion Pipeline (LB 158,750 — #1)
```bash
python work/run_sprint6_champion.py
```
This generates the full regime-invariant 140-feature bilateral + 113-feature causal matrices, trains the 30-model Dual Tri-Ensemble across 5 random seeds, runs the Calendar-Day Bayes Dynamic Program, and writes the champion submission:
- Output: `subs/sub26_sprint6_calendar_dp_champion.csv`

### 3. Alternative: Run the Lightweight 2-Stage Baseline (LB 155,815)
```bash
python train.py             # Stage 1: LightGBM -> work/p_test.npy (~45 min)
python predict_window.py    # Stage 2: Fast window search -> subs/sub05_window_lgb.csv (~1 min)
```

---

## Architectural Breakdown (Champion Pipeline)

The final architecture achieved #1 by addressing three foundational challenges: asymmetric loss penalties, severe temporal distribution shift, and compromise burst segmentation.

### 1. Regime-Invariant Feature Engineering (140 features)
- **Bilateral View (140 features)**: Forward + backward rolling transaction windows (1h, 6h, 24h, 7d, 30d counts, sums, means, maxima, and time deltas), merchant network velocity, and centered window stats.
- **Causal View (113 features)**: Purely past-oriented features excluding future lead terms. Crucial for evaluating the right tail of compromise windows where future lead counts artificially drop to zero.
- **Card Category-Rotation & Amount Z-Scores**: Captures category rotation dynamics while strictly excluding raw UTC hour priors (`cat_hr_risk`) that overfit across changing traffic regimes.

### 2. Dual Tri-Architecture Stage-1 Ensembles (30 Models)
- **5 Seeds $\times$ 3 Model Families (LightGBM, XGBoost, CatBoost) $\times$ 2 Views (Bilateral & Causal)**.
- Combines diverse decision boundaries: LightGBM for fast gradient boosting on leaf-wise trees, XGBoost for exact depth-wise regularized trees, and CatBoost for symmetric oblivious trees resilient to categorical overfitting.

### 3. Calendar-Day Semi-Markov Bayes Risk Decoder (Stage 2 DP)
- **Exact Generative Invariant**: Across all 10,593 training fraud transactions, frauds occur in a single contiguous burst per card spanning integer calendar days with zero interleaving clean transactions.
- **Bayesian Candidate Scoring**: Evaluates candidate windows using:
  $$\text{score}(W) = \sum_{t \in W} \left[\text{logit}(p_t) - \text{logit}(\pi)\right] + \log P(\text{length}) + \log P(\text{span}) + \text{tail\_w} \cdot \text{causal\_LLR}$$
- **Bayes-Optimal Posterior Marginal Decoding**: Under the asymmetric penalty function (+50 TP, -100 FN, -5 FP), the theoretical break-even marginal probability is:
  $$q_t \ge \frac{5}{155} \approx 0.03226$$
  Applying this threshold to posterior marginals captures low-scoring edge transactions with near-zero false-alarm risk.

---

## Submission & Sprint Milestones

| # | File / Pipeline | Flags | Public LB | Key Milestone & Notes |
|---|---|---|---|---|
| 1 | `subs/sub01_lgb_card_k5168.csv` | 5,168 | **−89,815** | Flag count anchored to train rate (0.755%); test prevalence was 2.23% (missed 5.4k frauds at -100 each). |
| 4 | `subs/sub04_lgb_prior_k32000.csv` | 32,000 | **123,760** | Fixed prevalence calibration; added regime-invariant hour prior (25.6% model gain). |
| 5 | `subs/sub05_window_lgb.csv` | 11,023 | **155,815** | Initial 2-stage window segmentation; reached 2nd place on leaderboard. |
| 9 | `subs/sub09_window_smooth01_min20.csv` | 10,934 | **155,955** | Sprint 2: Calibrated prior smoothing (smooth=0.1, min_score=20.0). |
| 12 | `subs/sub12_bilateral_sprint3.csv` | 10,690 | **158,145** | Sprint 3: Bilateral sequential hybrid + next_amt lead velocity + Semi-Markov DP (+2,190 pts jump). |
| 14 | `subs/sub14_recovered_short_bursts.csv` | 10,640 | **158,210** | Sprint 4: 108 features + restored short burst sensitivity (min_score=2.0). |
| 20 | `subs/sub20_sprint5_tri_model_master.csv` | 10,611 | **158,555** | Sprint 5: 134 features + 15-model Tri-Ensemble (LGB+XGB+CAT) + boundary-aware DP (+345 pts). |
| 23 | `subs/sub23_sprint6_pure_dp_champion.csv` | 10,601 | **158,575** | Sprint 6: Pure continuous DP boundary selection (gap to #1 down to 165 pts). |
| **26** | **`subs/sub26_sprint6_calendar_dp_champion.csv`** | **10,586** | **158,750** | **CHAMPION (#1 ON LEADERBOARD)**: 140f Regime-Invariant + 30-model Dual Tri-Ensemble + Calendar-Day Bayes DP. |

---

## Core Lessons & Domain Insights

1. **Excel Data Corruption**: `fraudTest.csv` had `cc_num` corrupted to scientific notation (`3.59623E+15`) in 466,881 of 469,843 rows, and lost second-level resolution in string timestamps. Both were fully recovered in `work/prep.py` because `(first, last, street)` uniquely maps 1:1 to `cc_num` across all 1,099 cards, and `unix_time` remains uncorrupted.
2. **Rotating Traffic Regimes**: In the synthetic dataset generator, legitimate transactions rotate through a ~12-hour block across months while fraud UTC hours remain static. Using raw hour or month variables severely overfits. Replacing them with a regime-invariant Bayesian prior resolved this shift.
3. **Purity of Compromise Bursts**: In ground-truth training data, every card experiences at most one compromise event, lasting 1–3 contiguous days. No clean transaction ever occurs during an active compromise window. Reframing the task from independent classification to sequence segmentation proved transformative.
4. **Metric Asymmetry**: With a -100 penalty for false negatives versus -5 for false alarms, recall heavily dominates. Sweeping fixed transaction thresholds was replaced by Bayesian posterior thresholding directly calibrated to the $5/155$ break-even ratio.

---

## File Structure

```
├── check_setup.py                      # Environment and dataset sanity checks
├── train.py                            # Baseline Stage 1 LightGBM trainer
├── predict_window.py                   # Baseline Stage 2 window predictor
├── isye7406_fraud_detection_sprint3.ipynb # Interactive exploration and validation notebook
├── submissions.csv                     # Complete audit log of all 27 submissions
├── report.md                           # Detailed engineering and forensic post-mortem
├── work/
│   ├── run_sprint6_champion.py         # Champion pipeline: 30-model Dual Tri-Ensemble + Calendar DP
│   ├── run_sprint5_master_pipeline.py  # Sprint 5 Tri-Ensemble pipeline
│   ├── run_sprint3_pipeline.py         # Sprint 3 Bilateral pipeline
│   ├── prep.py                         # Card key reconstruction and dataset ingestion
│   ├── feats.py                        # Base per-card rolling and behavioural features
│   ├── prior.py                        # Regime-invariant hour prior calculation
│   ├── window.py                       # Core segmentation search logic
│   ├── common.py                       # Evaluation metrics and time-based folds
│   ├── submit.py                       # Submission formatting and constraint validator
│   ├── leak_audit.py                   # Temporal lookahead leakage audit
│   └── audit_overfit.py                # Hyperparameter provenance & sensitivity audit
└── subs/                               # Output directory for generated submission files
```
