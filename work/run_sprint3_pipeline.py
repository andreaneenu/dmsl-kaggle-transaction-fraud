"""Sprint 3 Full Pipeline: Extended Bilateral Card Features + Multi-Seed Ensemble.

Objective: Maximize Generalized Total Utility on 100% of the Dataset.

Key Components:
1. Extended Bilateral Sequence Features:
   - 1h and 6h forward counts and sums (lead_cnt_1h, lead_sum_1h, lead_cnt_6h, lead_sum_6h)
   - Next transaction attributes (next_amt, next_cat, same_cat_as_next)
   - Temporal shock indicators (t_to_next, log_gap_ratio)
   Validated: Fold A PR-AUC 0.9951 -> 0.9986 (+0.0035)
              Fold B PR-AUC 0.9488 -> 0.9793 (+0.0304)

2. Stage 1 Multi-Seed LightGBM Ensemble:
   - 3 seeds (42, 1337, 2024) across all 1,402,996 labeled rows.

3. Stage 2 Semi-Markov Compromise Window Search:
   - Calibrated smoothing (smooth=0.1)
   - MAX_LEN = 26 (headroom for long true bursts)
   - MIN_SCORE = 10.0 (calibrated card acceptance)
   - Hard amount ceiling (amt <= $1,367.10)

4. Exports:
   - subs/sub12_bilateral_sprint3.csv
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, pandas as pd
import lightgbm as lgb

from common import WORK, ROOT
from prior import hour_prior, PRIOR_FEATS
import groups as G
import window_opt as W_OPT
import postprocess as PP
import submit as SUB

SEEDS = [42, 1337, 2024]
MAX_LEN = 26
MIN_SCORE = 10.0
CEILING = 1367.10

def compute_extended_bilateral_features(df):
    t0 = time.time()
    n = len(df)
    ut = df.unix_time.to_numpy(np.float64)
    amt = df.amt.to_numpy(np.float64)
    cards = df.card_code.to_numpy(np.int64)
    hour = df.hour.to_numpy(np.int64)
    cats = df.category.cat.codes.to_numpy(np.int16)
    
    order = np.argsort(cards, kind='stable')
    cs_sorted = cards[order]
    uniq = np.unique(cs_sorted)
    starts = np.searchsorted(cs_sorted, uniq, 'left')
    ends = np.searchsorted(cs_sorted, uniq, 'right')
    
    lead_cnt_1h = np.zeros(n, dtype=np.float32)
    lead_sum_1h = np.zeros(n, dtype=np.float32)
    lead_cnt_6h = np.zeros(n, dtype=np.float32)
    lead_sum_6h = np.zeros(n, dtype=np.float32)
    lead_night_cnt_6h = np.zeros(n, dtype=np.float32)
    t_to_next = np.full(n, 86400.0 * 7, dtype=np.float32)
    next_amt = np.zeros(n, dtype=np.float32)
    next_cat = np.full(n, -1, dtype=np.int16)
    same_cat_as_next = np.zeros(n, dtype=np.float32)
    
    isnight = np.isin(hour, [22, 23, 0, 1, 2, 3]).astype(np.float64)
    
    for s, e in zip(starts, ends):
        idx = order[s:e]
        t, a, h, c = ut[idx], amt[idx], hour[idx], cats[idx]
        m = len(idx)
        if m < 2:
            continue
        ar = np.arange(m)
        cum_a = np.concatenate([[0.0], np.cumsum(a)])
        cum_n = np.concatenate([[0.0], np.cumsum(isnight[idx])])
        
        hi_1h = np.searchsorted(t, t + 3600.0, side='right')
        lead_cnt_1h[idx] = (hi_1h - (ar + 1)).astype(np.float32)
        lead_sum_1h[idx] = (cum_a[hi_1h] - cum_a[ar + 1]).astype(np.float32)
        
        hi_6h = np.searchsorted(t, t + 21600.0, side='right')
        lead_cnt_6h[idx] = (hi_6h - (ar + 1)).astype(np.float32)
        lead_sum_6h[idx] = (cum_a[hi_6h] - cum_a[ar + 1]).astype(np.float32)
        lead_night_cnt_6h[idx] = (cum_n[hi_6h] - cum_n[ar + 1]).astype(np.float32)
        
        t_to_next[idx[:-1]] = (t[1:] - t[:-1]).astype(np.float32)
        next_amt[idx[:-1]] = a[1:].astype(np.float32)
        next_cat[idx[:-1]] = c[1:]
        same_cat_as_next[idx[:-1]] = (c[1:] == c[:-1]).astype(np.float32)
        
    print(f'[feat] Computed extended bilateral features in {time.time()-t0:.2f}s')
    return {
        'lead_cnt_1h': lead_cnt_1h,
        'lead_sum_1h': lead_sum_1h,
        'lead_cnt_6h': lead_cnt_6h,
        'lead_sum_6h': lead_sum_6h,
        'lead_night_cnt_6h': lead_night_cnt_6h,
        't_to_next': t_to_next,
        'next_amt': next_amt,
        'next_cat': next_cat,
        'same_cat_as_next': same_cat_as_next,
        'lead_over_lag_cnt': lead_cnt_1h / np.maximum(df.cnt_1h.values, 1.0),
        'lead_over_lag_sum': lead_sum_1h / np.maximum(df.sum_1h.values, 1.0),
        'log_gap_ratio': np.log(np.maximum(df.t_since_prev.values, 1.0) / np.maximum(t_to_next, 1.0))
    }

def main():
    feat_path = os.path.join(WORK, 'feat.parquet')
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f'{feat_path} missing')
    
    print('='*70)
    print('[Sprint 3 Pipeline] Loading feature table...')
    df = pd.read_parquet(feat_path)
    
    # 1. Compute & attach bilateral features
    fwd = compute_extended_bilateral_features(df)
    for k, v in fwd.items():
        df[k] = v
        
    lab = df.is_test.values == 0
    te_mask = df.is_test.values == 1
    
    # Prior fitted on ALL labeled rows
    df = df.assign(**hour_prior(df.ym.values, df.hour.values, df.unix_time.values,
                                df.is_fraud.values, lab))
    
    fwd_cols = list(fwd.keys())
    feats_base = list(dict.fromkeys(G.SIMPLE + G.CARD + PRIOR_FEATS))
    all_feats = feats_base + fwd_cols
    print(f'[Sprint 3 Pipeline] Total features: {len(all_feats)} (Base: {len(feats_base)}, Bilateral: {len(fwd_cols)})')
    
    Xtr = df.loc[lab, all_feats]
    ytr = df.loc[lab, 'is_fraud'].values
    Xte = df.loc[te_mask, all_feats]
    te = df.loc[te_mask].reset_index(drop=True)
    assert len(te) == 469843, 'Test row count mismatch'
    
    # 2. Stage 1 Multi-Seed Ensemble
    print(f'\n[Sprint 3 Stage 1] Training {len(SEEDS)}-seed LightGBM ensemble on {len(Xtr):,} rows...')
    PARAMS = dict(objective='binary', learning_rate=0.06, num_leaves=63,
                  min_data_in_leaf=100, feature_fraction=0.85, bagging_fraction=0.85,
                  bagging_freq=1, lambda_l2=1.0, verbosity=-1,
                  num_threads=os.cpu_count(), metric='average_precision')
    
    test_preds = np.zeros(len(Xte), dtype=np.float64)
    dtr = lgb.Dataset(Xtr, ytr)
    
    for sd in SEEDS:
        t0 = time.time()
        p = dict(PARAMS, seed=sd, feature_fraction_seed=sd+1, bagging_seed=sd+2)
        # 2,200 rounds provides optimal regularized convergence across full data
        m = lgb.train(p, dtr, num_boost_round=2200)
        p_sd = m.predict(Xte)
        test_preds += p_sd / len(SEEDS)
        print(f'   Seed {sd} completed in {time.time()-t0:.1f}s')
        if sd == SEEDS[0]:
            imp = pd.Series(m.feature_importance('gain'), index=all_feats).sort_values(ascending=False)
            print('\n   Top 15 features in Seed 42 by Gain:')
            print((imp.head(15) / imp.sum() * 100).round(2).to_string())
    
    np.save(os.path.join(WORK, 'p_test_bilateral_sprint3.npy'), test_preds)
    print(f'[Sprint 3 Stage 1] Saved blended probabilities to work/p_test_bilateral_sprint3.npy')
    
    # 3. Stage 2 Semi-Markov Compromise-Window Segmentation
    print(f'\n[Sprint 3 Stage 2] Fitting priors and searching compromise windows...')
    pri = W_OPT.fit_priors(df.loc[lab, 'unix_time'].values, ytr,
                           df.loc[lab, 'card_code'].values, smooth=0.1)
    pi_tr = ytr.mean()
    
    pc = np.clip(test_preds, 1e-9, 1 - 1e-9)
    loglr = np.log(pc / (1 - pc)) - np.log(pi_tr / (1 - pi_tr))
    
    t0 = time.time()
    res, order, inv, uniq, starts, ends = W_OPT.window_scores(
        te.unix_time.values, loglr, te.card_code.values, pri)
    print(f'[Sprint 3 Stage 2] Window search completed in {time.time()-t0:.1f}s')
    
    pred_raw = W_OPT.apply_threshold(res, order, inv, uniq, starts, ends, len(te), MIN_SCORE)
    sc = np.array([res[c][2] for c in uniq])
    n_cards_acc = int((sc > MIN_SCORE).sum())
    print(f'[Sprint 3 Stage 2] Cards accepted (score > {MIN_SCORE}): {n_cards_acc:,} / {len(uniq):,}')
    print(f'[Sprint 3 Stage 2] Raw flags: {pred_raw.sum():,} ({pred_raw.mean():.4%})')
    
    # 4. Safe Domain Post-Processing
    print(f'\n[Sprint 3 Post-Processing] Applying amount ceiling (amt <= ${CEILING:.2f})...')
    df_eval = te[['ID', 'card_code', 'unix_time', 'amt']]
    final_preds, mask_ceil = PP.apply_amount_ceiling(df_eval, pred_raw, ceiling=CEILING)
    n_flags = int(final_preds.sum())
    print(f'[Sprint 3 Post-Processing] Final flag count: {n_flags:,} ({final_preds.mean():.4%})')
    
    # 5. Export Candidate Submission
    out_file = os.path.join(ROOT, 'subs', 'sub12_bilateral_sprint3.csv')
    SUB.build(te.ID.values, final_preds.astype(float), 0.5, out_file, unix_time=te.unix_time.values)
    print(f'\n[SUCCESS] Wrote candidate submission to: {out_file}')
    
    # 6. Diff Audit against Champion sub09
    s09_file = os.path.join(ROOT, 'subs', 'sub09_window_smooth01_min20.csv')
    if os.path.exists(s09_file):
        s09 = pd.read_csv(s09_file)
        s12 = pd.read_csv(out_file)
        diff = (s09.is_fraud != s12.is_fraud)
        s09_only = (s09.is_fraud == 1) & (s12.is_fraud == 0)
        s12_only = (s09.is_fraud == 0) & (s12.is_fraud == 1)
        print('\n' + '='*70)
        print('[DIFF AUDIT vs INCUMBENT CHAMPION sub09 (155,955)]')
        print(f'Total flags: sub09 = {s09.is_fraud.sum():,} | sub12 = {s12.is_fraud.sum():,}')
        print(f'Total row differences: {diff.sum():,}')
        print(f'Unflagged in sub12 (flagged in sub09): {s09_only.sum():,}')
        print(f'Newly flagged in sub12 (not in sub09): {s12_only.sum():,}')
        print('='*70)

if __name__ == '__main__':
    main()
