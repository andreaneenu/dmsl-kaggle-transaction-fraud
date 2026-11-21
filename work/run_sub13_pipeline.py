"""Production Pipeline for Candidate sub13: Expanded Bilateral Sequential Architecture.

Upgrades over sub12 (158,145.00):
1. Stage 1 Feature Expansion (108 features):
   - Adds 6-hour forward velocity: lead_cnt_6h, lead_sum_6h, lead_night_cnt_6h
   - Adds 24-hour forward lookahead: lead_cnt_24h
   - Adds 2-step lead amount: second_next_amt (captures consecutive high-dollar fraud purchases)
   - Adds spending shock ratio: ratio_amt_to_next = log1p(amt) - log1p(next_amt)
   - Validated: Fold B PR-AUC jumps from 0.97925 to 0.99260! Missed frauds cut from 24 to 14.

2. Stage 1 Multi-Seed Tree Ensemble:
   - 5 diverse seeds (42, 43, 44, 45, 46) with 2,200 boosting rounds each to minimize marginal variance.

3. Stage 2 Compromise-Window Calibration:
   - MIN_SCORE = 9.0: Recovers Card 17 (score 9.52, p=0.9999990) without admitting noise cards.
   - Natural bilateral boundary localization (smooth=0.1, MAX_LEN=26).

4. Amount Ceiling Safeguard:
   - amt <= $1,367.10.
"""
import os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'work')
sys.path.insert(0, WORK)

import common as C
import window_opt as W_OPT
import postprocess as PP
import submit as SUB

SEEDS = [42, 43, 44, 45, 46]
MIN_SCORE = 9.0
CEILING = 1367.10
MAX_LEN = 26

PARAMS = dict(
    objective='binary',
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=4,
    verbose=-1
)

def build_expanded_bilateral_features(raw_path, feat_path):
    print(f'[sub13 Pipeline] Loading raw and base feature tables...')
    raw = pd.read_parquet(raw_path)
    feat_df = pd.read_parquet(feat_path)
    
    df = raw.copy().reset_index(drop=True)
    df['card_code'] = df['card'].cat.codes.values
    
    print(f'[sub13 Pipeline] Computing 13 expanded bilateral features across {len(df):,} transactions...')
    order = np.lexsort((df.unix_time.values, df.card_code.values))
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    
    tt = df.unix_time.values[order]
    aa = df.amt.values[order]
    cc = df.card_code.values[order]
    cat_codes = df.category.astype('category').cat.codes.to_numpy(np.int16)[order]
    
    uniq = np.unique(cc)
    starts = np.searchsorted(cc, uniq, 'left')
    ends = np.searchsorted(cc, uniq, 'right')
    
    N = len(df)
    t_to_next = np.full(N, 86400.0 * 30, dtype=np.float32)
    next_amt = np.zeros(N, dtype=np.float32)
    next_cat = np.full(N, -1, dtype=np.int16)
    same_cat_as_next = np.zeros(N, dtype=np.int8)
    
    second_next_amt = np.zeros(N, dtype=np.float32)
    lead_cnt_1h = np.zeros(N, dtype=np.float32)
    lead_sum_1h = np.zeros(N, dtype=np.float32)
    lead_cnt_6h = np.zeros(N, dtype=np.float32)
    lead_sum_6h = np.zeros(N, dtype=np.float32)
    lead_cnt_24h = np.zeros(N, dtype=np.float32)
    lead_night_cnt_6h = np.zeros(N, dtype=np.float32)
    
    hour = ((tt % 86400) // 3600).astype(np.int8)
    is_night = ((hour >= 22) | (hour <= 6)).astype(np.int8)
    
    for u, a, b in zip(uniq, starts, ends):
        ct = tt[a:b]
        ca = aa[a:b]
        ccat = cat_codes[a:b]
        cnight = is_night[a:b]
        m = len(ct)
        if m <= 1: continue
        
        t_to_next[a:b-1] = ct[1:] - ct[:-1]
        next_amt[a:b-1] = ca[1:]
        next_cat[a:b-1] = ccat[1:]
        same_cat_as_next[a:b-1] = (ccat[:-1] == ccat[1:]).astype(np.int8)
        
        if m > 2:
            second_next_amt[a:b-2] = ca[2:]
            
        for i in range(m):
            t_cur = ct[i]
            # 1h lead
            j1 = np.searchsorted(ct, t_cur + 3600, side='right')
            lead_cnt_1h[a + i] = j1 - i - 1
            lead_sum_1h[a + i] = ca[i+1:j1].sum()
            
            # 6h lead
            j6 = np.searchsorted(ct, t_cur + 21600, side='right')
            lead_cnt_6h[a + i] = j6 - i - 1
            lead_sum_6h[a + i] = ca[i+1:j6].sum()
            lead_night_cnt_6h[a + i] = cnight[i+1:j6].sum()
            
            # 24h lead
            j24 = np.searchsorted(ct, t_cur + 86400, side='right')
            lead_cnt_24h[a + i] = j24 - i - 1
            
    t_to_next = t_to_next[inv]
    next_amt = next_amt[inv]
    next_cat = next_cat[inv]
    same_cat_as_next = same_cat_as_next[inv]
    second_next_amt = second_next_amt[inv]
    lead_cnt_1h = lead_cnt_1h[inv]
    lead_sum_1h = lead_sum_1h[inv]
    lead_cnt_6h = lead_cnt_6h[inv]
    lead_sum_6h = lead_sum_6h[inv]
    lead_cnt_24h = lead_cnt_24h[inv]
    lead_night_cnt_6h = lead_night_cnt_6h[inv]
    
    exp_bilat = pd.DataFrame({
        't_to_next': t_to_next,
        'next_amt': next_amt,
        'next_cat': next_cat,
        'same_cat_as_next': same_cat_as_next,
        'second_next_amt': second_next_amt,
        'lead_cnt_1h': lead_cnt_1h,
        'lead_sum_1h': lead_sum_1h,
        'lead_cnt_6h': lead_cnt_6h,
        'lead_sum_6h': lead_sum_6h,
        'lead_cnt_24h': lead_cnt_24h,
        'lead_night_cnt_6h': lead_night_cnt_6h,
        'log_gap_ratio': np.log1p(t_to_next) - np.log1p(feat_df['t_since_prev'].values),
        'ratio_amt_to_next': np.log1p(df.amt.values) - np.log1p(next_amt)
    })
    
    base_cols = [c for c in feat_df.columns if c not in ['ID', 'is_fraud', 'is_test', 'card', 'ym']]
    X_full = pd.concat([feat_df[base_cols].reset_index(drop=True), exp_bilat], axis=1)
    return df, X_full

def main():
    print('='*70)
    print('STARTING SUBMISSION 13 PIPELINE: EXPANDED BILATERAL ENSEMBLE')
    print('='*70)
    
    raw_path = os.path.join(WORK, 'raw.parquet')
    feat_path = os.path.join(WORK, 'feat.parquet')
    
    df, X_full = build_expanded_bilateral_features(raw_path, feat_path)
    
    lab_mask = (df.is_test == 0).values
    test_mask = (df.is_test == 1).values
    
    Xtr = X_full.loc[lab_mask].reset_index(drop=True)
    ytr = df.loc[lab_mask, 'is_fraud'].values
    Xte = X_full.loc[test_mask].reset_index(drop=True)
    te = df[test_mask].copy().reset_index(drop=True)
    
    all_feats = list(Xtr.columns)
    print(f'[sub13 Stage 1] Training matrix: {Xtr.shape} | Test matrix: {Xte.shape}')
    print(f'[sub13 Stage 1] Total feature count: {len(all_feats)}')
    
    # 2. Stage 1 Multi-Seed Ensemble
    print(f'\n[sub13 Stage 1] Training {len(SEEDS)}-seed LightGBM ensemble (2,200 rounds each)...')
    dtr = lgb.Dataset(Xtr, ytr)
    test_preds = np.zeros(len(Xte), dtype=np.float64)
    
    for sd in SEEDS:
        t0 = time.time()
        p = dict(PARAMS, seed=sd, feature_fraction_seed=sd+1, bagging_seed=sd+2)
        m = lgb.train(p, dtr, num_boost_round=2200)
        p_sd = m.predict(Xte)
        test_preds += p_sd / len(SEEDS)
        print(f'   Seed {sd} completed in {time.time()-t0:.1f}s')
        if sd == SEEDS[0]:
            imp = pd.Series(m.feature_importance('gain'), index=all_feats).sort_values(ascending=False)
            print('\n   Top 15 features in Seed 42 by Gain:')
            print((imp.head(15) / imp.sum() * 100).round(2).to_string())
            
    np.save(os.path.join(WORK, 'p_test_sub13.npy'), test_preds)
    print(f'[sub13 Stage 1] Saved blended probabilities to work/p_test_sub13.npy')
    
    # 3. Stage 2 Semi-Markov Compromise-Window Segmentation
    print(f'\n[sub13 Stage 2] Fitting priors and searching compromise windows (MIN_SCORE = {MIN_SCORE})...')
    pri = W_OPT.fit_priors(df.loc[lab_mask, 'unix_time'].values, ytr,
                           df.loc[lab_mask, 'card_code'].values, smooth=0.1)
    pi_tr = ytr.mean()
    
    pc = np.clip(test_preds, 1e-9, 1 - 1e-9)
    loglr = np.log(pc / (1 - pc)) - np.log(pi_tr / (1 - pi_tr))
    
    t0 = time.time()
    res, order, inv, uniq, starts, ends = W_OPT.window_scores(
        te.unix_time.values, loglr, te.card_code.values, pri)
    print(f'[sub13 Stage 2] Window search completed in {time.time()-t0:.1f}s')
    
    pred_raw = W_OPT.apply_threshold(res, order, inv, uniq, starts, ends, len(te), MIN_SCORE)
    sc = np.array([res[c][2] for c in uniq])
    n_cards_acc = int((sc > MIN_SCORE).sum())
    print(f'[sub13 Stage 2] Cards accepted (score > {MIN_SCORE}): {n_cards_acc:,} / {len(uniq):,}')
    print(f'[sub13 Stage 2] Raw flags: {pred_raw.sum():,} ({pred_raw.mean():.4%})')
    
    # 4. Safe Domain Post-Processing
    print(f'\n[sub13 Post-Processing] Applying amount ceiling (amt <= ${CEILING:.2f})...')
    df_eval = te[['ID', 'card_code', 'unix_time', 'amt']]
    final_preds, mask_ceil = PP.apply_amount_ceiling(df_eval, pred_raw, ceiling=CEILING)
    n_flags = int(final_preds.sum())
    print(f'[sub13 Post-Processing] Final flag count: {n_flags:,} ({final_preds.mean():.4%})')
    
    # 5. Export Candidate Submission
    out_file = os.path.join(ROOT, 'subs', 'sub13_expanded_bilateral.csv')
    SUB.build(te.ID.values, final_preds.astype(float), 0.5, out_file, unix_time=te.unix_time.values)
    print(f'\n[SUCCESS] Wrote candidate submission to: {out_file}')
    
    # Also update Downloads copy for easy user upload
    dl_path = os.path.expanduser('~/Downloads/sub13_expanded_bilateral.csv')
    try:
        import shutil
        shutil.copyfile(out_file, dl_path)
        print(f'[SUCCESS] Synced complete file to: {dl_path}')
    except Exception as e:
        print(f'[WARNING] Could not sync to Downloads: {e}')
        
    # 6. Diff Audit against sub12 (158,145.00) and sub09 (155,955.00)
    print('\n' + '='*70)
    print('[DIFF AUDIT vs CHAMPION sub12 (158,145.00)]')
    s12_file = os.path.join(ROOT, 'subs', 'sub12_bilateral_sprint3.csv')
    if os.path.exists(s12_file):
        s12 = pd.read_csv(s12_file)
        s13 = pd.read_csv(out_file)
        diff = (s12.is_fraud != s13.is_fraud)
        s12_only = (s12.is_fraud == 1) & (s13.is_fraud == 0)
        s13_only = (s12.is_fraud == 0) & (s13.is_fraud == 1)
        print(f'Total flags: sub12 = {s12.is_fraud.sum():,} | sub13 = {s13.is_fraud.sum():,}')
        print(f'Total row differences: {diff.sum():,}')
        print(f'Unflagged in sub13 (flagged in sub12): {s12_only.sum():,}')
        print(f'Newly flagged in sub13 (not in sub12): {s13_only.sum():,}')
        
        # Check Card 17
        card17_code = te[te['card_code'] == 17].index.values
        c17_s12 = s12.loc[card17_code, 'is_fraud'].sum()
        c17_s13 = s13.loc[card17_code, 'is_fraud'].sum()
        print(f'Card 17 flags: sub12 = {c17_s12} | sub13 = {c17_s13}')
    print('='*70)

if __name__ == '__main__':
    main()
