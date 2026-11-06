"""Diagnose the window model and check threshold stability.

Separates the two error sources, because they behave very differently between
the folds and the real test set:

  (1) CARD error   -- accepting a card that has no compromise window at all
  (2) WINDOW error -- picking the wrong run on a card that IS compromised

In a 6-month fold only ~35% of cards are compromised, so (1) dominates. In the
real test period ~96% of cards are compromised, so (1) nearly vanishes there and
(2) is what matters. Measuring them apart tells us which fold number transfers.

Caches fold predictions so later experiments need no refit.
"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lightgbm as lgb
from common import FOLDS, WORK
from prior import hour_prior, PRIOR_FEATS
import groups as G
import window as W

PARAMS = dict(objective='binary', learning_rate=0.08, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, lambda_l2=1.0, verbosity=-1,
              metric='average_precision', num_threads=os.cpu_count())
FEATS = list(dict.fromkeys(G.SIMPLE + G.CARD + PRIOR_FEATS))


def get_fold(df, fold):
    """Fit (or load) the per-transaction model for one fold."""
    cache = os.path.join(WORK, f'fold{fold}_pred.npz')
    ym = df.ym.values; lab = df.is_test.values == 0
    f = FOLDS[fold]
    mtr = (ym >= f['train'][0]) & (ym <= f['train'][1]) & lab
    mva = (ym >= f['valid'][0]) & (ym <= f['valid'][1]) & lab
    d = df.assign(**hour_prior(ym, df.hour.values, df.unix_time.values,
                               df.is_fraud.values, mtr))
    ytr = d.loc[mtr, 'is_fraud'].values
    yva = d.loc[mva, 'is_fraud'].values
    if os.path.exists(cache):
        z = np.load(cache); p_va = z['p_va']
    else:
        m = lgb.train(dict(PARAMS, seed=42), lgb.Dataset(d.loc[mtr, FEATS], ytr),
                      1800, valid_sets=[lgb.Dataset(d.loc[mva, FEATS], yva)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        p_va = m.predict(d.loc[mva, FEATS], num_iteration=m.best_iteration)
        np.savez_compressed(cache, p_va=p_va)
    pri = W.fit_priors(d.loc[mtr, 'unix_time'].values, ytr,
                       d.loc[mtr, 'card_code'].values)
    pi = ytr.mean()
    return d, mva, yva, p_va, pri, pi


def main():
    df = pd.read_parquet(os.path.join(WORK, 'feat.parquet'))
    store = {}
    for fold in ['A', 'B']:
        t0 = time.time()
        d, mva, yva, p_va, pri, pi = get_fold(df, fold)
        pc = np.clip(p_va, 1e-9, 1 - 1e-9)
        loglr = np.log(pc / (1 - pc)) - np.log(pi / (1 - pi))
        tv = d.loc[mva, 'unix_time'].values
        cv = d.loc[mva, 'card_code'].values
        res, order, inv, uniq, starts, ends = W.window_scores(tv, loglr, cv, pri)
        print(f'\n===== FOLD {fold}  ({time.time()-t0:.0f}s)  n_va={mva.sum():,} '
              f'pos={yva.sum():,}  cards={len(uniq):,}')

        # which cards truly have a window in this period
        truth = pd.Series(yva).groupby(cv).sum()
        true_card = {c: (truth.get(c, 0) > 0) for c in uniq}
        n_true = sum(true_card.values())

        # ---- WINDOW error, measured ONLY on genuinely compromised cards
        tp = fp = fn = 0; exact = 0
        c_sorted = cv[order]
        y_sorted = yva[order]
        for card, a, b in zip(uniq, starts, ends):
            if not true_card[card]:
                continue
            i, j, sc = res[card]
            yy = y_sorted[a:b]
            pred = np.zeros(len(yy), dtype=int); pred[i:j] = 1
            tp += int(((pred == 1) & (yy == 1)).sum())
            fp += int(((pred == 1) & (yy == 0)).sum())
            fn += int(((pred == 0) & (yy == 1)).sum())
            if (pred == yy).all(): exact += 1
        print(f'  (2) WINDOW error on the {n_true:,} truly-compromised cards:')
        print(f'      precision={tp/max(tp+fp,1):7.3%}  recall={tp/max(tp+fn,1):7.3%}  '
              f'exact window recovered = {exact:,}/{n_true:,} = {exact/max(n_true,1):.2%}')
        print(f'      -> utility if every compromised card were accepted: '
              f'{50*tp-100*fn-5*fp:,.0f} ({(50*tp-100*fn-5*fp)/yva.sum():.2f}/fraud)')

        # ---- CARD error: how separable are compromised vs clean cards?
        sc_true = np.array([res[c][2] for c in uniq if true_card[c]])
        sc_false = np.array([res[c][2] for c in uniq if not true_card[c]])
        print(f'  (1) CARD score separation: compromised median={np.median(sc_true):8.1f} '
              f'(q10={np.quantile(sc_true,.1):7.1f})   clean median={np.median(sc_false):8.1f} '
              f'(q90={np.quantile(sc_false,.9):7.1f})')
        store[fold] = (res, order, inv, uniq, starts, ends, yva, n_true, len(uniq))

    # ---- fine threshold sweep, shared across folds
    print('\n' + '=' * 78)
    print('FINE threshold sweep (utility per fraud), shared min_score:')
    print(f'{"min_score":>10s} {"fold A":>10s} {"fold B":>10s} {"mean":>10s}')
    grid = list(range(-10, 61, 2))
    best = (-9e9, None); rows = []
    for ms in grid:
        v = []
        for fo in ['A', 'B']:
            res, order, inv, uniq, starts, ends, yva, _, _ = store[fo]
            pred = W.apply_threshold(res, order, inv, uniq, starts, ends, len(yva), ms)
            tp = int(((yva == 1) & (pred == 1)).sum())
            fp = int(((yva == 0) & (pred == 1)).sum())
            fn = int(((yva == 1) & (pred == 0)).sum())
            v.append((50 * tp - 100 * fn - 5 * fp) / yva.sum())
        rows.append((ms, v[0], v[1], (v[0] + v[1]) / 2))
        if (v[0] + v[1]) / 2 > best[0]: best = ((v[0] + v[1]) / 2, ms)
    for ms, a, b, m in rows:
        star = '  <--' if ms == best[1] else ''
        print(f'{ms:10d} {a:10.2f} {b:10.2f} {m:10.2f}{star}')
    print(f'\nBEST shared min_score = {best[1]}  (mean {best[0]:.2f}/fraud)')
    near = [r for r in rows if r[3] >= best[0] - 0.5]
    print(f'within 0.5/fraud of best: min_score in [{min(r[0] for r in near)}, '
          f'{max(r[0] for r in near)}]')


if __name__ == '__main__':
    main()
