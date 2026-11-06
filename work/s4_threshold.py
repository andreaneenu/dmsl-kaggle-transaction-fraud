"""Gates 1 + 3: seed noise and threshold stability for the chosen feature set.

Produces, for each fold:
  - max utility per seed (-> std = the noise floor)
  - the utility-vs-threshold curve, averaged over seeds
  - the plateau: widest threshold band where utility stays within 1% of max
  - utility at a single SHARED threshold chosen on both folds jointly
"""
import sys, os; sys.path.insert(0, 'work')
import numpy as np, pandas as pd
from harness import eval_fold
from common import sweep_threshold, TP_V, FN_V, FP_V
import groups as G

SEEDS = [42, 1337, 2024]
P = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0)
FEATS = list(dict.fromkeys(G.SIMPLE + G.CARD))     # set C
GRID = np.unique(np.concatenate([
    np.geomspace(1e-4, 0.05, 240), np.linspace(0.05, 0.95, 180)]))


def plateau(thr, util, frac=0.01):
    """Widest contiguous threshold band where utility >= max - frac*|max|."""
    u = np.asarray(util); t = np.asarray(thr)
    cut = u.max() - frac * abs(u.max())
    ok = u >= cut
    best = (0, None, None); i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            if t[j] / max(t[i], 1e-12) > best[0]:
                best = (t[j] / max(t[i], 1e-12), t[i], t[j])
            i = j + 1
        else:
            i += 1
    return best                                   # (ratio, lo, hi)


def main():
    df = pd.read_parquet('work/feat.parquet')
    print(f'{len(FEATS)} features, seeds={SEEDS}\n')
    store = {}
    for fold in ['A', 'B']:
        curves, maxu, thrs, yv = [], [], [], None
        for sd in SEEDS:
            r, p, _, _, yva = eval_fold(df, FEATS, fold, P, nrounds=4000, es=200, seed=sd)
            t, u, c = sweep_threshold(yva, p, grid=GRID)
            curves.append(c.util.to_numpy()); maxu.append(u); thrs.append(t); yv = yva
            print(f'  fold {fold} seed {sd}: auc={r["auc"]:.5f} pr={r["pr_auc"]:.5f} '
                  f'iter={r["best_iter"]:4d} best_thr={t:.5f} util={u:>10,.0f} '
                  f'u/f={u/r["n_pos_va"]:7.3f} posrate={r["posrate"]:.5f}')
        npos = int(yv.sum())
        store[fold] = dict(curve=np.mean(curves, axis=0), npos=npos,
                           maxu=np.array(maxu), thrs=np.array(thrs))
        m, s = np.mean(maxu), np.std(maxu, ddof=1)
        print(f'  fold {fold}: n_pos={npos}  max_util mean={m:,.0f} std={s:,.0f} '
              f'(2*std={2*s:,.0f})  -> per fraud mean={m/npos:.3f} std={s/npos:.3f}')
        rt, lo, hi = plateau(GRID, store[fold]['curve'])
        print(f'  fold {fold}: 1%-plateau thr in [{lo:.5f}, {hi:.5f}]  width ratio {rt:,.0f}x\n')

    # ---- shared threshold: maximize mean utility-per-fraud across folds
    perf = np.mean([store[f]['curve'] / store[f]['npos'] for f in ['A', 'B']], axis=0)
    k = int(np.argmax(perf))
    shared = float(GRID[k])
    print(f'=== SHARED threshold maximizing mean util/fraud: {shared:.5f}  '
          f'(mean u/f = {perf[k]:.3f})')
    rt, lo, hi = plateau(GRID, perf)
    print(f'    joint 1%-plateau: [{lo:.5f}, {hi:.5f}]  width ratio {rt:,.0f}x')
    for f in ['A', 'B']:
        c = store[f]['curve']; n = store[f]['npos']
        print(f'    fold {f}: u/f at shared={c[k]/n:7.3f}   at own argmax='
              f'{c.max()/n:7.3f}   loss={(c.max()-c[k])/n:6.3f}')
    # +-20% band check (gate 3)
    print('\n=== gate 3: utility within +-20% of the shared threshold')
    for f in ['A', 'B']:
        c = store[f]['curve'] / store[f]['npos']
        for mult, tag in [(0.8, '-20%'), (1.0, 'chosen'), (1.2, '+20%')]:
            j = int(np.argmin(abs(GRID - shared * mult)))
            print(f'    fold {f} {tag:7s} thr={GRID[j]:.5f}  u/f={c[j]:7.3f}')
    np.save('work/thr_grid.npy', GRID)
    np.save('work/thr_curves.npy',
            np.array([store['A']['curve'], store['B']['curve']]))
    np.save('work/thr_npos.npy', np.array([store['A']['npos'], store['B']['npos']]))
    print(f'\nSHARED_THRESHOLD={shared:.6f}')


if __name__ == '__main__':
    main()
