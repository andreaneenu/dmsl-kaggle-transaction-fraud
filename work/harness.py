"""Fold harness: trains a model per fold, sweeps threshold, reports utility."""
import numpy as np, pandas as pd, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import (utility, sweep_threshold, util_context, FOLDS, log_experiment,
                    TP_V, FN_V, FP_V, SEED)
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

def lgb_max_util(preds, dset):
    y = dset.get_label()
    _, u, _ = sweep_threshold(y, preds)
    return 'max_util', u, True   # higher is better

def fit_lgb(Xtr, ytr, Xva, yva, params, nrounds=3000, es=100, seed=SEED, verbose=0,
            es_metric='average_precision'):
    """es_metric: metric driving early stopping. Max-utility is a step function of
    the scores and far too jumpy to stop on reliably; PR-AUC is smooth and is
    dominated by the same low-threshold region the utility metric cares about."""
    p = dict(objective='binary', verbosity=-1, seed=seed,
             feature_fraction_seed=seed+1, bagging_seed=seed+2,
             num_threads=os.cpu_count())
    p['metric'] = 'None' if es_metric == 'util' else es_metric
    p.update({k: v for k, v in params.items() if k != 'metric'})
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, reference=dtr, free_raw_data=False)
    cbs = [lgb.early_stopping(es, verbose=False)]
    if verbose: cbs.append(lgb.log_evaluation(verbose))
    m = lgb.train(p, dtr, num_boost_round=nrounds, valid_sets=[dva],
                  feval=lgb_max_util if es_metric == 'util' else None, callbacks=cbs)
    return m

def eval_fold(df, feat_cols, fold, params, nrounds=3000, es=100, seed=SEED,
              model='lgb', verbose=0, es_metric='average_precision'):
    f = FOLDS[fold]; ym = df['ym'].values
    mtr = (ym >= f['train'][0]) & (ym <= f['train'][1]) & (df.is_test.values == 0)
    mva = (ym >= f['valid'][0]) & (ym <= f['valid'][1]) & (df.is_test.values == 0)
    Xtr, ytr = df.loc[mtr, feat_cols], df.loc[mtr, 'is_fraud'].values
    Xva, yva = df.loc[mva, feat_cols], df.loc[mva, 'is_fraud'].values
    t0 = time.time()
    m = fit_lgb(Xtr, ytr, Xva, yva, params, nrounds, es, seed, verbose, es_metric)
    p = m.predict(Xva, num_iteration=m.best_iteration)
    thr, u, curve = sweep_threshold(yva, p)
    ctx = util_context(yva, u)
    return dict(fold=fold, n_tr=int(mtr.sum()), n_va=int(mva.sum()),
                n_pos_va=ctx['n_pos'], auc=roc_auc_score(yva, p),
                pr_auc=average_precision_score(yva, p), best_thr=thr, max_util=u,
                frac_of_max=ctx['frac_of_max'], util_per_fraud=ctx['util_per_fraud'],
                allzero=ctx['allzero'], best_iter=m.best_iteration,
                secs=round(time.time()-t0, 1),
                posrate=float(curve.loc[curve.util.idxmax(), 'posrate']),
                tp=int(curve.loc[curve.util.idxmax(),'tp']),
                fn=int(curve.loc[curve.util.idxmax(),'fn']),
                fp=int(curve.loc[curve.util.idxmax(),'fp'])), p, curve, m, yva

def run(df, feat_cols, params, label, nrounds=3000, es=100, seed=SEED,
        notes='', log=True, verbose=0, es_metric='average_precision'):
    rows, extras = [], {}
    for fold in ['A', 'B']:
        r, p, curve, m, yva = eval_fold(df, feat_cols, fold, params, nrounds, es, seed,
                                        verbose=verbose, es_metric=es_metric)
        rows.append(r); extras[fold] = (p, curve, m, yva)
    rep = pd.DataFrame(rows)
    mean_upf = rep.util_per_fraud.mean()
    print(f'\n=== {label}  ({len(feat_cols)} feats, seed={seed})')
    print(rep[['fold','n_pos_va','auc','pr_auc','best_thr','max_util','frac_of_max',
               'util_per_fraud','posrate','tp','fn','fp','best_iter','secs']]
          .to_string(index=False, float_format=lambda v: f'{v:,.4f}'))
    print(f'mean util/fraud = {mean_upf:,.3f}   (max possible 50.0, all-zeros -100.0)')
    if log:
        log_experiment(dict(label=label, n_feats=len(feat_cols), seed=seed,
            params=str(params), notes=notes,
            **{f'{k}_{r.fold}': getattr(r, k) for r in rep.itertuples()
               for k in ['auc','pr_auc','best_thr','max_util','frac_of_max',
                         'util_per_fraud','posrate','best_iter']},
            mean_util_per_fraud=mean_upf,
            mean_frac_of_max=rep.frac_of_max.mean(),
            feats=';'.join(feat_cols)))
    return rep, extras
