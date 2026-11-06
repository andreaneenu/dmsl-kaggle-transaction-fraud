"""Test the regime-invariant hour prior against the previous feature sets.

The prior is fitted on each fold's TRAINING labels only and recomputed per fold,
so there is no leakage from the validation period.
"""
import sys; sys.path.insert(0, 'work')
import numpy as np, pandas as pd, time, os
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from common import FOLDS
from prior import hour_prior, PRIOR_FEATS
import groups as G

PARAMS = dict(objective='binary', learning_rate=0.12, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, lambda_l2=1.0, verbosity=-1,
              metric='average_precision', num_threads=os.cpu_count())
RATES = np.unique(np.concatenate([np.linspace(0.003, 0.03, 271),
                                  np.linspace(0.03, 0.08, 51)]))
BASE = list(dict.fromkeys(G.SIMPLE + G.CARD))
SETS = {
    'old (card only)':        BASE,
    'old + concurrent share': BASE + G.REGIME_CUR,
    'old + hour PRIOR':       BASE + PRIOR_FEATS,
    'old + PRIOR + conc':     BASE + PRIOR_FEATS + G.REGIME_CUR,
    'PRIOR, no raw hour':     [c for c in BASE if c != 'hour'] + PRIOR_FEATS,
}


def util_at_rates(y, p, rates):
    y = np.asarray(y).astype(np.int8)
    ys = y[np.argsort(-np.asarray(p, float))]
    ctp = np.concatenate([[0], np.cumsum(ys)])
    n, npos = len(ys), int(ys.sum())
    ks = np.clip((rates * n).round().astype(int), 0, n)
    tp = ctp[ks]
    return 50.0 * tp - 100.0 * (npos - tp) - 5.0 * (ks - tp)


def main():
    df = pd.read_parquet('work/feat.parquet')
    ym = df.ym.values; lab = df.is_test.values == 0
    res = {}
    for fold in ['B', 'A']:
        f = FOLDS[fold]
        mtr = (ym >= f['train'][0]) & (ym <= f['train'][1]) & lab
        mva = (ym >= f['valid'][0]) & (ym <= f['valid'][1]) & lab
        # prior fitted on this fold's training rows ONLY
        P = hour_prior(ym, df.hour.values, df.unix_time.values,
                       df.is_fraud.values, mtr)
        d = df
        for k, v in P.items():
            d[k] = v
        yva = d.loc[mva, 'is_fraud'].values
        vm = d.loc[mva, 'ym'].values
        print(f'\n===== FOLD {fold}  train {f["train"]} valid {f["valid"]} '
              f'n_va={mva.sum():,} pos={yva.sum()}', flush=True)
        for name, feats in SETS.items():
            feats = list(dict.fromkeys(feats))
            t0 = time.time()
            dtr = lgb.Dataset(d.loc[mtr, feats], d.loc[mtr, 'is_fraud'].values)
            dva = lgb.Dataset(d.loc[mva, feats], yva, reference=dtr)
            m = lgb.train(dict(PARAMS, seed=42), dtr, 1500, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            p = m.predict(d.loc[mva, feats], num_iteration=m.best_iteration)
            u = util_at_rates(yva, p, RATES)
            k = int(np.argmax(u))
            res[(fold, name)] = u.max() / yva.sum()
            print(f'  {name:24s} iter={m.best_iteration:4d} '
                  f'auc={roc_auc_score(yva,p):.5f} pr={average_precision_score(yva,p):.5f} '
                  f'u/f={u.max()/yva.sum():6.2f} @rate={RATES[k]:.4f} '
                  f'({time.time()-t0:.0f}s)', flush=True)
            kk = int(0.011 * len(p))
            pred = (p >= np.partition(p, -kk)[-kk]).astype(int)
            pm = []
            for mm in sorted(set(vm)):
                s = vm == mm
                tp = int(((yva[s] == 1) & (pred[s] == 1)).sum())
                fn = int(((yva[s] == 1) & (pred[s] == 0)).sum())
                fp = int(((yva[s] == 0) & (pred[s] == 1)).sum())
                pm.append(f'{mm[-2:]}:{(50*tp-100*fn-5*fp)/max(tp+fn,1):5.1f}')
            print('        per-month u/f  ' + '  '.join(pm), flush=True)
    print('\n===== SUMMARY utility per fraud')
    names = list(SETS)
    print(f'  {"set":24s} {"fold A":>8s} {"fold B":>8s} {"mean":>8s}')
    for n in names:
        a, b = res[('A', n)], res[('B', n)]
        print(f'  {n:24s} {a:8.2f} {b:8.2f} {(a+b)/2:8.2f}')


if __name__ == '__main__':
    main()
