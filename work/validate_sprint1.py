"""Offline Validation Study for Sprint 1 (Fold A and Fold B).

Evaluates:
1. Baseline Window Segmentation (smooth=1.0, window.py)
2. Refined Prior Smoothing (smooth=0.1, window_opt.py)
3. Safe Post-Processing (amount ceiling + boundary trimming)
4. Card Acceptance Calibration (sweep of MIN_SCORE)

Outputs complete metrics: TP, FP, FN, Precision, Recall, Utility, and Window Lengths.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lightgbm as lgb
from common import FOLDS, utility
from prior import hour_prior, PRIOR_FEATS
import groups as G
import window as W
import window_opt as W_OPT
from postprocess import apply_amount_ceiling, apply_boundary_trim

PARAMS = dict(objective='binary', learning_rate=0.08, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.9,
              bagging_freq=1, lambda_l2=1.0, verbosity=-1,
              metric='average_precision', num_threads=os.cpu_count())
NROUNDS, ES = 1800, 100
FEATS = list(dict.fromkeys(G.SIMPLE + G.CARD + PRIOR_FEATS))


def eval_utility(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    u = 50.0 * tp - 100.0 * fn - 5.0 * fp
    npos = int(y_true.sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(u=u, u_per_fraud=u / max(npos, 1), tp=tp, fp=fp, fn=fn,
                prec=prec, rec=rec, npos=npos, nflag=tp + fp)


def main():
    feat_path = 'work/feat.parquet'
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f'{feat_path} missing')

    df = pd.read_parquet(feat_path)
    ym = df.ym.values
    lab = df.is_test.values == 0

    results = []

    for fold in ['A', 'B']:
        f = FOLDS[fold]
        mtr = (ym >= f['train'][0]) & (ym <= f['train'][1]) & lab
        mva = (ym >= f['valid'][0]) & (ym <= f['valid'][1]) & lab
        d = df.assign(**hour_prior(ym, df.hour.values, df.unix_time.values,
                                   df.is_fraud.values, mtr))
        ytr = d.loc[mtr, 'is_fraud'].values
        yva = d.loc[mva, 'is_fraud'].values
        npos_va = int(yva.sum())

        print(f'\n{"="*70}\n[VALIDATION] FOLD {fold} (Train {f["train"]} -> Valid {f["valid"]})'
              f'  Valid Tx: {mva.sum():,}  Frauds: {npos_va:,}', flush=True)

        t0 = time.time()
        m = lgb.train(dict(PARAMS, seed=42),
                      lgb.Dataset(d.loc[mtr, FEATS], ytr), NROUNDS,
                      valid_sets=[lgb.Dataset(d.loc[mva, FEATS], yva)],
                      callbacks=[lgb.early_stopping(ES, verbose=False)])
        p_va = m.predict(d.loc[mva, FEATS], num_iteration=m.best_iteration)
        print(f'  LGB trained: iter={m.best_iteration} ({time.time()-t0:.1f}s)', flush=True)

        pi_tr = ytr.mean()
        pc = np.clip(p_va, 1e-9, 1 - 1e-9)
        loglr_va = np.log(pc / (1 - pc)) - np.log(pi_tr / (1 - pi_tr))

        t_va = d.loc[mva, 'unix_time'].values
        c_va = d.loc[mva, 'card_code'].values
        amt_va = d.loc[mva, 'amt'].values
        id_va = d.loc[mva, 'ID'].values

        df_va_eval = pd.DataFrame({'ID': id_va, 'card_code': c_va,
                                   'unix_time': t_va, 'amt': amt_va})

        # Test both smooth=1.0 and smooth=0.1
        for smooth in [1.0, 0.1]:
            pri = W_OPT.fit_priors(d.loc[mtr, 'unix_time'].values, ytr,
                                   d.loc[mtr, 'card_code'].values, smooth=smooth)
            res, order, inv, uniq, starts, ends = W_OPT.window_scores(
                t_va, loglr_va, c_va, pri)

            print(f'\n  --- Prior Smoothing = {smooth} (mean len prior {pri["len_mean"]:.2f}) ---')
            # Sweep MIN_SCORE
            for ms in [0.0, 10.0, 15.0, 20.0, 24.0, 30.0]:
                pred_raw = W_OPT.apply_threshold(res, order, inv, uniq, starts, ends,
                                                  len(yva), ms)
                m_raw = eval_utility(yva, pred_raw)

                # Apply Safe Post-Processing (ceiling + boundary trim)
                pred_pp, _ = apply_amount_ceiling(df_va_eval, pred_raw)
                pred_pp, _, _ = apply_boundary_trim(df_va_eval, pred_pp, p_test=p_va,
                                                    first_min_amt=5.00,
                                                    last_min_amt=5.00,
                                                    prob_floor=0.05)
                m_pp = eval_utility(yva, pred_pp)

                delta_u = m_pp['u'] - m_raw['u']
                delta_fp = m_raw['fp'] - m_pp['fp']
                delta_fn = m_pp['fn'] - m_raw['fn']

                print(f'    MIN_SCORE={ms:4.1f} | '
                      f'Raw: U={m_raw["u"]:9,.0f} (u/f={m_raw["u_per_fraud"]:6.2f}, Prec={m_raw["prec"]:6.2%}, Rec={m_raw["rec"]:6.2%}, FP={m_raw["fp"]:4d}) | '
                      f'PostProc: U={m_pp["u"]:9,.0f} (u/f={m_pp["u_per_fraud"]:6.2f}, Delta_U={delta_u:+4.0f}, dFP={delta_fp:+3d}, dFN={delta_fn:+3d})')

                results.append(dict(fold=fold, smooth=smooth, min_score=ms,
                                    raw_u=m_raw['u'], raw_uf=m_raw['u_per_fraud'],
                                    raw_fp=m_raw['fp'], raw_fn=m_raw['fn'],
                                    pp_u=m_pp['u'], pp_uf=m_pp['u_per_fraud'],
                                    pp_fp=m_pp['fp'], pp_fn=m_pp['fn'],
                                    delta_u=delta_u))

    res_df = pd.DataFrame(results)
    print(f'\n{"="*70}\n[SUMMARY MATRIX]')
    print(res_df.to_string())


if __name__ == '__main__':
    main()
