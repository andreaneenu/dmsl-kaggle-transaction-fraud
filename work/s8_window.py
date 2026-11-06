"""Validate compromise-window segmentation on Fold A and Fold B.

Everything is fitted on each fold's TRAINING rows (the per-transaction model, the
window length/span priors, the prevalence) and evaluated on the fold's held-out
months. No leaderboard quantity is used anywhere in this file.

Note the folds are HARDER than the real test here: in a 6-month validation
period only ~1/3 of cards are compromised, whereas test packs a window into
nearly every card. So the model must also decide WHETHER a card has a window,
which on test is close to a given.
"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lightgbm as lgb
from common import FOLDS, utility
from prior import hour_prior, PRIOR_FEATS
import groups as G
import window as W

PARAMS = dict(objective='binary', learning_rate=0.08, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, lambda_l2=1.0, verbosity=-1,
              metric='average_precision', num_threads=os.cpu_count())
NROUNDS, ES = 1800, 100
FEATS = list(dict.fromkeys(G.SIMPLE + G.CARD + PRIOR_FEATS))


def util_at_k(y, p, ks):
    """Baseline: rank transactions and flag the top k."""
    y = np.asarray(y).astype(np.int8)
    ys = y[np.argsort(-np.asarray(p, float))]
    ctp = np.concatenate([[0], np.cumsum(ys)])
    npos = int(ys.sum()); out = []
    for k in ks:
        k = min(k, len(ys)); tp = ctp[k]
        out.append((k, 50.0 * tp - 100.0 * (npos - tp) - 5.0 * (k - tp), tp))
    return out


def main():
    df = pd.read_parquet('work/feat.parquet')
    ym = df.ym.values; lab = df.is_test.values == 0
    summary = {}
    for fold in ['A', 'B']:
        f = FOLDS[fold]
        mtr = (ym >= f['train'][0]) & (ym <= f['train'][1]) & lab
        mva = (ym >= f['valid'][0]) & (ym <= f['valid'][1]) & lab
        d = df.assign(**hour_prior(ym, df.hour.values, df.unix_time.values,
                                   df.is_fraud.values, mtr))
        ytr = d.loc[mtr, 'is_fraud'].values
        yva = d.loc[mva, 'is_fraud'].values
        print(f'\n===== FOLD {fold}  train {f["train"]} valid {f["valid"]}'
              f'  n_va={mva.sum():,} pos={yva.sum():,}', flush=True)

        t0 = time.time()
        m = lgb.train(dict(PARAMS, seed=42),
                      lgb.Dataset(d.loc[mtr, FEATS], ytr), NROUNDS,
                      valid_sets=[lgb.Dataset(d.loc[mva, FEATS], yva)],
                      callbacks=[lgb.early_stopping(ES, verbose=False)])
        p_va = m.predict(d.loc[mva, FEATS], num_iteration=m.best_iteration)
        print(f'  per-transaction model: iter={m.best_iteration} ({time.time()-t0:.0f}s)',
              flush=True)

        # ---- priors from the fold's TRAINING labels only
        pri = W.fit_priors(d.loc[mtr, 'unix_time'].values, ytr,
                           d.loc[mtr, 'card_code'].values)
        pi = ytr.mean()
        print(f'  priors from train: {pri["n_windows"]:,} windows over '
              f'{pri["n_cards"]:,} cards, mean len {pri["len_mean"]:.1f}, '
              f'mean span {pri["span_mean"]:.2f}d;  prevalence pi={pi:.5f}')

        # ---- likelihood ratio per validation transaction
        pc = np.clip(p_va, 1e-9, 1 - 1e-9)
        loglr = np.log(pc / (1 - pc)) - np.log(pi / (1 - pi))

        tv = d.loc[mva, 'unix_time'].values
        cv = d.loc[mva, 'card_code'].values
        t1 = time.time()
        res, order, inv, uniq, starts, ends = W.window_scores(tv, loglr, cv, pri)
        print(f'  window search over {len(uniq):,} cards ({time.time()-t1:.0f}s)')

        scores = np.array([res[c][2] for c in uniq])
        n_true = int(pd.Series(yva).groupby(cv).sum().gt(0).sum())
        print(f'  cards with a TRUE window in this period: {n_true:,} / {len(uniq):,}')

        # ---- sweep the accept threshold
        print(f'\n  {"min_score":>10s} {"cards":>7s} {"flags":>8s} {"TP":>7s} '
              f'{"FP":>7s} {"FN":>7s} {"prec":>8s} {"recall":>8s} {"utility":>11s} {"u/fraud":>8s}')
        best = (-9e18, None)
        for ms in [-200, -100, -50, -20, -10, 0, 10, 20, 50, 100, 200, 400]:
            pred = W.apply_threshold(res, order, inv, uniq, starts, ends, len(yva), ms)
            tp = int(((yva == 1) & (pred == 1)).sum())
            fp = int(((yva == 0) & (pred == 1)).sum())
            fn = int(((yva == 1) & (pred == 0)).sum())
            u = 50 * tp - 100 * fn - 5 * fp
            nc = int((scores > ms).sum())
            if u > best[0]: best = (u, ms, tp, fp, fn, nc)
            print(f'  {ms:10d} {nc:7,d} {tp+fp:8,d} {tp:7,d} {fp:7,d} {fn:7,d} '
                  f'{tp/max(tp+fp,1):8.2%} {tp/max(tp+fn,1):8.2%} {u:11,.0f} '
                  f'{u/len(yva[yva==1]):8.2f}')
        u, ms, tp, fp, fn, nc = best
        print(f'\n  BEST window model: min_score={ms}  utility={u:,.0f}  '
              f'u/fraud={u/yva.sum():.2f}  (cards accepted {nc:,}/{n_true:,} true)')

        # ---- baseline: same model, flag top-k transactions
        print('\n  BASELINE (rank transactions, flag top k):')
        bl = util_at_k(yva, p_va, [int(yva.sum() * r) for r in (1.0, 1.5, 2.0, 3.0, 4.0)])
        bb = max(bl, key=lambda r: r[1])
        for k, uu, tp2 in bl:
            print(f'    k={k:7,d}  TP={tp2:6,d}  utility={uu:11,.0f}  u/fraud={uu/yva.sum():8.2f}')
        print(f'    best baseline u/fraud = {bb[1]/yva.sum():.2f}')
        summary[fold] = dict(win=u / yva.sum(), base=bb[1] / yva.sum(),
                             npos=int(yva.sum()), ms=ms)

    print('\n' + '=' * 70)
    print(f'{"fold":>6s} {"window u/fraud":>16s} {"baseline u/fraud":>18s} {"delta":>10s} {"min_score":>10s}')
    for fo in ['A', 'B']:
        s = summary[fo]
        print(f'{fo:>6s} {s["win"]:16.2f} {s["base"]:18.2f} '
              f'{s["win"]-s["base"]:+10.2f} {s["ms"]:10d}')
    print('(max possible +50 per fraud, all-zeros -100)')


if __name__ == '__main__':
    main()
