"""Does the concurrent (non-lagging) hour-share fix the regime-flip blind spot?

Compares the previous feature set against the same set plus REGIME_CUR, and
reports utility per fraud BROKEN DOWN BY VALIDATION MONTH, because the damage is
concentrated in the first month or two after the legit-traffic block rotates.
"""
import sys; sys.path.insert(0, 'work')
import numpy as np, pandas as pd, time, os
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from common import FOLDS
import groups as G

# fast settings: this is a relative A/B, not a final fit
PARAMS = dict(objective='binary', learning_rate=0.12, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, lambda_l2=1.0, verbosity=-1,
              metric='average_precision', num_threads=os.cpu_count())
RATES = np.unique(np.concatenate([np.linspace(0.003, 0.03, 271),
                                  np.linspace(0.03, 0.08, 51)]))
SETS = {
    'old  (lagging 30d only)': list(dict.fromkeys(G.SIMPLE + G.CARD)),
    'new  (+concurrent share)': list(dict.fromkeys(G.SIMPLE + G.CARD + G.REGIME_CUR)),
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
    out = {}
    for fold in ['B', 'A']:
        f = FOLDS[fold]
        mtr = (ym >= f['train'][0]) & (ym <= f['train'][1]) & lab
        mva = (ym >= f['valid'][0]) & (ym <= f['valid'][1]) & lab
        yva = df.loc[mva, 'is_fraud'].values
        vm = df.loc[mva, 'ym'].values
        print(f'\n===== FOLD {fold}  train {f["train"]}  valid {f["valid"]}  '
              f'n_va={mva.sum():,} pos={yva.sum()}')
        for name, feats in SETS.items():
            t0 = time.time()
            dtr = lgb.Dataset(df.loc[mtr, feats], df.loc[mtr, 'is_fraud'].values)
            dva = lgb.Dataset(df.loc[mva, feats], yva, reference=dtr)
            m = lgb.train(dict(PARAMS, seed=42), dtr, 1500, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            p = m.predict(df.loc[mva, feats], num_iteration=m.best_iteration)
            u = util_at_rates(yva, p, RATES)
            k = int(np.argmax(u))
            print(f'  {name:26s} iter={m.best_iteration:4d} auc={roc_auc_score(yva,p):.5f} '
                  f'pr={average_precision_score(yva,p):.5f} '
                  f'bestU={u.max():>9,.0f} u/f={u.max()/yva.sum():6.2f} '
                  f'@rate={RATES[k]:.4f} ({time.time()-t0:.0f}s)')
            # per-month breakdown at a FIXED rate of 0.011 (the shared rule)
            thr = np.partition(p, -int(0.011 * len(p)))[-int(0.011 * len(p))]
            pred = (p >= thr).astype(int)
            rows = []
            for mm in sorted(set(vm)):
                s = vm == mm
                tp = int(((yva[s] == 1) & (pred[s] == 1)).sum())
                fn = int(((yva[s] == 1) & (pred[s] == 0)).sum())
                fp = int(((yva[s] == 0) & (pred[s] == 1)).sum())
                uu = 50 * tp - 100 * fn - 5 * fp
                rows.append(dict(ym=mm, n=int(s.sum()), pos=tp + fn, tp=tp, fn=fn,
                                 fp=fp, util=uu,
                                 u_per_fraud=round(uu / max(tp + fn, 1), 2)))
            print(pd.DataFrame(rows).to_string(index=False))
            out[(fold, name)] = u.max() / yva.sum()
    print('\n===== SUMMARY (utility per fraud at each fold\'s own best rate)')
    for fold in ['A', 'B']:
        a = out[(fold, 'old  (lagging 30d only)')]
        b = out[(fold, 'new  (+concurrent share)')]
        print(f'  fold {fold}: old {a:6.2f} -> new {b:6.2f}   delta {b-a:+.2f}')


if __name__ == '__main__':
    main()
