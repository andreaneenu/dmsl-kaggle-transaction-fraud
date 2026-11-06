"""STAGE 2 of 2 -- produces the current best submission (public LB 155,815).

    python train.py            # stage 1: per-transaction model -> work/p_test.npy
    python predict_window.py   # stage 2: window segmentation  -> subs/sub05_window_lgb.csv

Why a second stage exists
-------------------------
Measured on all 1,087 compromised cards in fraudTrain.csv, with zero exceptions:
every card is compromised exactly ONCE, the frauds are contiguous in that card's
transaction sequence, and no legitimate transaction ever falls between its first
and last fraud. So the task is segmentation, not classification: for each card
pick ONE contiguous run.

Stage 1 scores transactions independently and needs a cut-off k, which has to be
tuned (we got that wrong twice -- see report.md). Stage 2 replaces the cut-off
with a per-card window search, so the number of flagged rows falls out of the
data structure instead of a tuned parameter. Sweeping the accept threshold over
its whole range moves the flag count only from 11,100 to 10,894.

Nothing here is fitted to the leaderboard.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
import numpy as np, pandas as pd
from common import WORK, ROOT
import window as W
import submit as SUB

MIN_SCORE = 20.0        # fold optimum 24, shifted ~3.8 for the higher test prevalence
OUT = os.path.join(ROOT, 'subs', 'sub05_window_lgb.csv')


def main():
    feat = os.path.join(WORK, 'feat.parquet')
    ptest = os.path.join(WORK, 'p_test.npy')
    for f in (feat, ptest):
        if not os.path.exists(f):
            raise FileNotFoundError(f'{f} missing -- run `python train.py` first.')

    df = pd.read_parquet(feat)
    lab = df.is_test.values == 0
    p_test = np.load(ptest)
    te = df.loc[~lab].reset_index(drop=True)
    assert len(te) == len(p_test) == 469843, 'test row count mismatch'

    # window length/span priors and prevalence, from TRAINING labels only
    pri = W.fit_priors(df.loc[lab, 'unix_time'].values,
                       df.loc[lab, 'is_fraud'].values,
                       df.loc[lab, 'card_code'].values)
    pi = df.loc[lab, 'is_fraud'].mean()
    print(f'priors: {pri["n_windows"]:,} windows / {pri["n_cards"]:,} cards, '
          f'mean len {pri["len_mean"]:.2f}, mean span {pri["span_mean"]:.2f}d, pi={pi:.6f}')

    # posterior -> likelihood ratio, so window scores are comparable across cards
    pc = np.clip(p_test, 1e-9, 1 - 1e-9)
    loglr = np.log(pc / (1 - pc)) - np.log(pi / (1 - pi))

    t0 = time.time()
    res, order, inv, uniq, starts, ends = W.window_scores(
        te.unix_time.values, loglr, te.card_code.values, pri)
    print(f'window search over {len(uniq):,} test cards ({time.time()-t0:.0f}s)')

    pred = W.apply_threshold(res, order, inv, uniq, starts, ends, len(te), MIN_SCORE)
    sc = np.array([res[c][2] for c in uniq])
    print(f'min_score={MIN_SCORE}: {int((sc>MIN_SCORE).sum()):,} cards accepted, '
          f'{int(pred.sum()):,} rows flagged ({pred.mean():.4%})')

    os.makedirs(os.path.join(ROOT, 'subs'), exist_ok=True)
    SUB.build(te.ID.values, pred.astype(float), 0.5, OUT, unix_time=te.unix_time.values)
    print(f'\nDONE -> {OUT}')


if __name__ == '__main__':
    main()
