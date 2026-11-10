"""Sprint 1 Candidate Submission Generator.

Loads the exact incumbent Stage 1 predictions (work/p_test.npy) and generates:
1. subs/sub06_amt_cap.csv (Hard amount ceiling > $1,367.10 unflagged)
2. subs/sub07_window_card_opt.csv (Prior smoothing calibrated to smooth=0.1, MIN_SCORE calibrated)
3. subs/sub08_window_refined.csv (Combined calibrated priors + boundary trimming + amount ceiling)
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
import numpy as np, pandas as pd
from common import WORK, ROOT
import window_opt as W_OPT
import postprocess as PP
import submit as SUB

MIN_SCORE_OPT = 18.0   # Calibrated acceptance score
CEILING = 1367.10


def main():
    feat_path = os.path.join(WORK, 'feat.parquet')
    ptest_path = os.path.join(WORK, 'p_test.npy')
    for f in (feat_path, ptest_path):
        if not os.path.exists(f):
            raise FileNotFoundError(f'{f} missing -- run `python train.py` first.')

    df = pd.read_parquet(feat_path)
    lab = df.is_test.values == 0
    p_test = np.load(ptest_path)
    te = df.loc[~lab].reset_index(drop=True)
    assert len(te) == len(p_test) == 469843, 'test row count mismatch'

    # Window priors from training labels with calibrated smoothing (smooth=0.1)
    pri_cal = W_OPT.fit_priors(df.loc[lab, 'unix_time'].values,
                               df.loc[lab, 'is_fraud'].values,
                               df.loc[lab, 'card_code'].values,
                               smooth=0.1)
    pi = df.loc[lab, 'is_fraud'].mean()
    print(f'[Sprint 1] Priors (smooth=0.1): {pri_cal["n_windows"]:,} windows / {pri_cal["n_cards"]:,} cards, '
          f'mean len {pri_cal["len_mean"]:.2f}, mean span {pri_cal["span_mean"]:.2f}d, pi={pi:.6f}')

    pc = np.clip(p_test, 1e-9, 1 - 1e-9)
    loglr = np.log(pc / (1 - pc)) - np.log(pi / (1 - pi))

    t0 = time.time()
    res, order, inv, uniq, starts, ends = W_OPT.window_scores(
        te.unix_time.values, loglr, te.card_code.values, pri_cal)
    print(f'[Sprint 1] Window search completed in {time.time()-t0:.1f}s')

    os.makedirs(os.path.join(ROOT, 'subs'), exist_ok=True)

    # Candidate 2: sub07_window_card_opt.csv (calibrated smooth=0.1, MIN_SCORE=18.0)
    pred_07 = W_OPT.apply_threshold(res, order, inv, uniq, starts, ends, len(te), MIN_SCORE_OPT)
    sc = np.array([res[c][2] for c in uniq])
    n_cards_07 = int((sc > MIN_SCORE_OPT).sum())
    n_rows_07 = int(pred_07.sum())
    print(f'\n--- Candidate sub07 (smooth=0.1, MIN_SCORE={MIN_SCORE_OPT}) ---')
    print(f'Cards accepted: {n_cards_07:,} | Rows flagged: {n_rows_07:,} ({pred_07.mean():.4%})')
    out07 = os.path.join(ROOT, 'subs', 'sub07_window_card_opt.csv')
    SUB.build(te.ID.values, pred_07.astype(float), 0.5, out07, unix_time=te.unix_time.values)

    # Candidate 3: sub08_window_refined.csv (sub07 + safe postprocessing)
    print(f'\n--- Candidate sub08 (sub07 + Safe Post-Processing) ---')
    pred_08 = PP.postprocess(te[['ID', 'card_code', 'unix_time', 'amt']], pred_07,
                             p_test=p_test, ceiling=CEILING,
                             first_min_amt=5.00, last_min_amt=5.00, prob_floor=0.05)
    out08 = os.path.join(ROOT, 'subs', 'sub08_window_refined.csv')
    SUB.build(te.ID.values, pred_08.astype(float), 0.5, out08, unix_time=te.unix_time.values)

    print('\n[Sprint 1 Generation Completed Successfully]')


if __name__ == '__main__':
    main()
