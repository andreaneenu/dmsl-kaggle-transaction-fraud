"""Apply compromise-window segmentation to the test set and write a submission.

Fold-validated at 49.35 (A) / 48.31 (B) utility per fraud against a +50 ceiling,
versus 46.90 / 39.21 for the per-transaction baseline on identical data.

Two things differ between a fold and the real test period, and both are handled
explicitly rather than by copying a fold number across:

  * PREVALENCE OF COMPROMISE. A 6-month fold has ~35% of cards compromised; the
    test period has ~96% (≈10,479 frauds / ≈9.7 per window / 1,097 cards). The
    accept threshold carries an implicit prior on that, so it is shifted by
    log(.96/.04) - log(.35/.65) ≈ 3.8 in favour of accepting.
  * COST ASYMMETRY ON THE CARD DECISION. Rejecting a compromised card costs
    ~10x100 = 1,000; accepting a clean one costs ~10x5 = 50. So be permissive.

Nothing here is fitted to the leaderboard. The per-transaction model, the window
priors and the prevalence all come from training labels; the ~10,479 fraud count
comes from the dead-hour count on UNLABELED rows.
"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import WORK, ROOT
import window as W
import submit as SUB

MIN_SCORE = 20.0          # fold optimum 24, shifted ~3.8 for test prevalence
OUT = os.path.join(ROOT, 'subs', 'sub05_window_lgb.csv')


def main():
    df = pd.read_parquet(os.path.join(WORK, 'feat.parquet'))
    lab = df.is_test.values == 0
    p_test = np.load(os.path.join(WORK, 'p_test.npy'))
    te = df.loc[~lab].reset_index(drop=True)
    assert len(te) == len(p_test) == 469843

    # ---- priors and prevalence from ALL labelled rows
    pri = W.fit_priors(df.loc[lab, 'unix_time'].values,
                       df.loc[lab, 'is_fraud'].values,
                       df.loc[lab, 'card_code'].values)
    pi = df.loc[lab, 'is_fraud'].mean()
    print(f'priors: {pri["n_windows"]:,} windows over {pri["n_cards"]:,} cards, '
          f'mean len {pri["len_mean"]:.2f}, mean span {pri["span_mean"]:.2f}d')
    print(f'prevalence pi = {pi:.6f}')

    pc = np.clip(p_test, 1e-9, 1 - 1e-9)
    loglr = np.log(pc / (1 - pc)) - np.log(pi / (1 - pi))

    t0 = time.time()
    res, order, inv, uniq, starts, ends = W.window_scores(
        te.unix_time.values, loglr, te.card_code.values, pri)
    print(f'window search over {len(uniq):,} test cards ({time.time()-t0:.0f}s)')

    sc = np.array([res[c][2] for c in uniq])
    ln = np.array([res[c][1] - res[c][0] for c in uniq])
    print(f'\ncard best-window scores: median={np.median(sc):.1f} '
          f'q05={np.quantile(sc,.05):.1f} q25={np.quantile(sc,.25):.1f} '
          f'q75={np.quantile(sc,.75):.1f}')
    print(f'window lengths: median={np.median(ln):.0f} mean={ln.mean():.2f} '
          f'(train mean {pri["len_mean"]:.2f})')

    print(f'\n{"min_score":>10s} {"cards kept":>11s} {"flags":>8s} {"vs ~10,479 frauds":>19s}')
    for ms in [-1e9, -20, 0, 10, 20, 24, 30, 40, 60]:
        keep = sc > ms
        print(f'{ms:10.0f} {keep.sum():11,d} {int(ln[keep].sum()):8,d} '
              f'{ln[keep].sum()/10479:19.3f}')

    pred = W.apply_threshold(res, order, inv, uniq, starts, ends, len(te), MIN_SCORE)
    n = int(pred.sum())
    print(f'\nCHOSEN min_score={MIN_SCORE}: {int((sc>MIN_SCORE).sum()):,} cards, '
          f'{n:,} flags ({n/len(te):.4%} of test)')
    print(f'  expected frauds ~10,479 -> implied precision if all windows correct: '
          f'{min(10479,n)/max(n,1):.1%}')

    SUB.build(te.ID.values, pred.astype(float), 0.5, OUT,
              unix_time=te.unix_time.values)
    np.save(os.path.join(WORK, 'win_card_scores.npy'), sc)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
