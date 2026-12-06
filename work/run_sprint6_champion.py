"""Production Pipeline for Sprint 6 Champion Architecture (sub26).

Upgrades validated cleanly on out-of-time Fold B & Fold A (+3,280 combined CV utility):
1. Regime-Invariant Feature Expansion (140 Bilateral / 113 Causal features):
   - Retains Sprint 5's 134 bilateral + global merchant network dynamics.
   - Adds 5 card category-rotation features (7d, 30d, and centered excluding [t-2d, t+2d]).
   - Adds category amount z-score fitted strictly on labeled training data.
   - Strictly excludes raw UTC hour priors (cat_hr_risk) & correlated same-day aggregates
     to preserve invariance across unseen traffic regime shifts (proven on Fold B & Test).

2. Dual Tri-Architecture Stage-1 Ensembles (30 models total: 5 seeds x LGB, XGB, CAT x 2 views):
   - Bilateral Tri-Ensemble (140 feats): optimal for window interior and onset detection.
   - Causal Tri-Ensemble (113 past-only feats): eliminates lookahead bias on right-tail
     transactions (where lead_cnt=0 and t_to_next drops back to normal shopping).

3. Calendar-Day Semi-Markov Bayes Risk Decoder (ZERO manual overrides, no ceiling clip):
   - Enforces the exact whole-UTC-calendar-day generative invariant verified across
     10,593 / 10,593 training fraud rows (0 legit txns ever occur inside [d0..d1]).
   - Scores every valid 1-day [d0] and 2-day [d0, d0+1] candidate using logP(k) + logP(L|k)
     plus Causal-weighted tail likelihood (tail_w=0.9 validated on Fold A & B).
   - Applies Bayes-optimal Posterior Marginal decoding under 30:1 penalty asymmetry:
     q_t >= 5 / 155 (0.03226).
"""
import os
import sys
import time
import shutil
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'work')
sys.path.insert(0, WORK)

import submit as SUB
from run_sprint5_master_pipeline import build_sprint5_features, logit, inv_logit

SEEDS = [42, 43, 44, 45, 46]
N_THREADS = min(12, os.cpu_count() or 8)
MIN_SCORE = 2.0
MAX_LEN = 26
TAIL_CAUSAL_WEIGHT = 0.9
Q_THRESHOLD = 5.0 / 155.0  # Bayes-optimal threshold under +150 TP vs -5 FP

LOOKAHEAD_COLS = [
    't_to_next', 'next_amt', 'next_cat', 'same_cat_as_next', 'second_next_amt',
    'lead_cnt_1h', 'lead_sum_1h', 'lead_max_amt_1h',
    'lead_cnt_6h', 'lead_sum_6h', 'lead_max_amt_6h', 'lead_night_cnt_6h', 'lead_net_cnt_6h', 'lead_net_sum_6h',
    'lead_cnt_24h', 'lead_max_amt_24h',
    'log_gap_ratio', 'ratio_amt_to_next', 'ratio_amt_to_max6h',
    'merch_dt_next', 'merch_log_dt_next', 'merch_gap_ratio', 'merch_lead_cnt_1h', 'merch_lead_cnt_6h',
    'card_cat_share_c14d', 'card_cat_mode_share_c14d', 'card_cat_diff_from_mode',
]

LGB_PARAMS = dict(
    objective='binary',
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=N_THREADS,
    verbose=-1,
)

XGB_PARAMS = dict(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.035,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=N_THREADS,
    eval_metric='logloss',
)

CAT_PARAMS = dict(
    iterations=1100,
    depth=6,
    learning_rate=0.04,
    thread_count=N_THREADS,
    allow_writing_files=False,
    verbose=0,
)


def build_sprint6_features(raw_path, feat_path):
    """Build 140 regime-invariant features on train+test without using labels."""
    df, X_s5 = build_sprint5_features(raw_path, feat_path)
    N = len(df)
    print(f'[Sprint 6] Computing 5 card category-rotation features across {N:,} rows...', flush=True)

    cat_codes = df['category'].astype('category').cat.codes.to_numpy(np.int16)
    n_cats = int(cat_codes.max()) + 1

    order = np.lexsort((df['unix_time'].values, df['card_code'].values))
    inv = np.empty_like(order)
    inv[order] = np.arange(N)

    cc = df['card_code'].values[order]
    tt = df['unix_time'].values[order]
    cats = cat_codes[order]

    uniq = np.unique(cc)
    starts = np.searchsorted(cc, uniq, 'left')
    ends = np.searchsorted(cc, uniq, 'right')

    card_cat_share_7d = np.full(N, np.nan, dtype=np.float32)
    card_cat_share_30d = np.full(N, np.nan, dtype=np.float32)
    card_cat_share_c14d = np.full(N, np.nan, dtype=np.float32)
    card_cat_mode_share_c14d = np.full(N, np.nan, dtype=np.float32)

    for a, b in zip(starts, ends):
        ct = tt[a:b]
        ccat = cats[a:b]
        m = len(ct)
        ar = np.arange(m)
        H = np.zeros((m + 1, n_cats), dtype=np.float32)
        np.add.at(H, (ar + 1, ccat), 1.0)
        H = np.cumsum(H, axis=0)

        p7 = np.searchsorted(ct, ct - 7 * 86400, side='left')
        p30 = np.searchsorted(ct, ct - 30 * 86400, side='left')
        cnt7 = np.maximum(ar - p7, 0).astype(np.float32)
        cnt30 = np.maximum(ar - p30, 0).astype(np.float32)

        card_cat_share_7d[a:b] = np.where(cnt7 > 0, (H[ar, ccat] - H[p7, ccat]) / np.maximum(cnt7, 1.0), np.nan)
        card_cat_share_30d[a:b] = np.where(cnt30 > 0, (H[ar, ccat] - H[p30, ccat]) / np.maximum(cnt30, 1.0), np.nan)

        l_out = np.searchsorted(ct, ct - 14 * 86400, side='left')
        l_in = np.searchsorted(ct, ct - 2 * 86400, side='left')
        r_in = np.searchsorted(ct, ct + 2 * 86400, side='right')
        r_out = np.searchsorted(ct, ct + 14 * 86400, side='right')
        ctx_vecs = (H[l_in] - H[l_out]) + (H[r_out] - H[r_in])
        ctx_tot = ctx_vecs.sum(axis=1)

        card_cat_share_c14d[a:b] = np.where(ctx_tot > 0, ctx_vecs[ar, ccat] / np.maximum(ctx_tot, 1.0), np.nan)
        card_cat_mode_share_c14d[a:b] = np.where(ctx_tot > 0, ctx_vecs.max(axis=1) / np.maximum(ctx_tot, 1.0), np.nan)

    cat_rot_df = pd.DataFrame({
        'card_cat_share_7d': card_cat_share_7d[inv],
        'card_cat_share_30d': card_cat_share_30d[inv],
        'card_cat_share_c14d': card_cat_share_c14d[inv],
        'card_cat_mode_share_c14d': card_cat_mode_share_c14d[inv],
        'card_cat_diff_from_mode': (card_cat_mode_share_c14d[inv] - card_cat_share_c14d[inv]).astype(np.float32),
    })

    X_full = pd.concat([X_s5.reset_index(drop=True), cat_rot_df], axis=1)
    df['day'] = (df['unix_time'].values // 86400).astype(np.int64)
    return df, X_full


def train_tri_ensemble(Xtr, ytr, Xte, tag):
    """Train 5-seed LGBM + XGB + CAT ensemble and return logit-blended predictions."""
    cached_blend = os.path.join(WORK, f'p_test_sprint6_{tag}_blend.npy')
    if os.path.exists(cached_blend):
        print(f'[Sprint 6 Stage 1:{tag}] Loaded cached blend from {cached_blend}', flush=True)
        return np.load(cached_blend)

    n_te = len(Xte)
    p_lgb_tot = np.zeros(n_te, dtype=np.float64)
    p_xgb_tot = np.zeros(n_te, dtype=np.float64)
    p_cat_tot = np.zeros(n_te, dtype=np.float64)
    dtr_lgb = lgb.Dataset(Xtr, ytr, free_raw_data=False)

    print(f'\n[Sprint 6 Stage 1:{tag}] Training 15 models ({Xtr.shape[1]} feats, {N_THREADS} threads)...', flush=True)
    for i, sd in enumerate(SEEDS, 1):
        t0 = time.time()
        m_l = lgb.train(dict(LGB_PARAMS, seed=sd, feature_fraction_seed=sd + 1, bagging_seed=sd + 2),
                        dtr_lgb, num_boost_round=2200)
        p_lgb_tot += m_l.predict(Xte) / len(SEEDS)
        t_l = time.time() - t0

        t0 = time.time()
        m_x = xgb.XGBClassifier(**dict(XGB_PARAMS, random_state=sd))
        m_x.fit(Xtr, ytr)
        p_xgb_tot += m_x.predict_proba(Xte)[:, 1] / len(SEEDS)
        t_x = time.time() - t0

        t0 = time.time()
        m_c = CatBoostClassifier(**dict(CAT_PARAMS, random_seed=sd))
        m_c.fit(Xtr, ytr)
        p_cat_tot += m_c.predict_proba(Xte)[:, 1] / len(SEEDS)
        t_c = time.time() - t0

        print(f'   Seed {sd} ({i}/{len(SEEDS)}): LGB {t_l:.1f}s | XGB {t_x:.1f}s | CAT {t_c:.1f}s', flush=True)

    log_blend = 0.45 * logit(p_lgb_tot) + 0.35 * logit(p_cat_tot) + 0.20 * logit(p_xgb_tot)
    p_blend = inv_logit(log_blend)

    np.save(os.path.join(WORK, f'p_test_sprint6_{tag}_lgb.npy'), p_lgb_tot)
    np.save(os.path.join(WORK, f'p_test_sprint6_{tag}_xgb.npy'), p_xgb_tot)
    np.save(os.path.join(WORK, f'p_test_sprint6_{tag}_cat.npy'), p_cat_tot)
    np.save(cached_blend, p_blend)
    return p_blend


def fit_calendar_day_priors(train_df):
    """Fit 1-day vs 2-day priors and conditional burst length distributions from training labels."""
    day_spans = []
    lens_by_k = {1: [], 2: []}
    for _, grp in train_df.groupby('card_code', sort=False):
        f = grp[grp['is_fraud'] == 1]
        if len(f) == 0:
            continue
        k = int(f['day'].max() - f['day'].min() + 1)
        if k in (1, 2):
            day_spans.append(k)
            lens_by_k[k].append(len(f))

    p_1d = float(np.mean([k == 1 for k in day_spans]))
    p_2d = 1.0 - p_1d
    log_len_k = {}
    for k in (1, 2):
        lh = np.bincount(np.clip(lens_by_k[k], 0, MAX_LEN), minlength=MAX_LEN + 1).astype(float)
        lh[:2] = 0.0
        log_len_k[k] = np.log((lh + 0.1) / (lh.sum() + 0.1 * (MAX_LEN + 1)))
    return p_1d, p_2d, log_len_k


def decode_calendar_day_bayes(te_df, loglr_bilat, loglr_causal, p_1d, p_2d, log_len_k):
    """Compute per-transaction posterior marginal probability over {1-day, 2-day} calendar windows."""
    n = len(te_df)
    q_vals = np.zeros(n, dtype=np.float64)
    map_preds = np.zeros(n, dtype=np.int8)
    n_acc_cards = 0

    for _, grp in te_df.groupby('card_code', sort=False):
        idx_orig = grp.index.values
        o = np.argsort(grp['unix_time'].values)
        idx_orig = idx_orig[o]
        days = grp['day'].values[o]
        lb = loglr_bilat[idx_orig]
        lc = loglr_causal[idx_orig]

        u_days = np.unique(days)
        cand_days = set(int(d) for d in u_days)
        all_d_starts = sorted(cand_days | set(int(d) - 1 for d in u_days))
        day_to_slice = {int(d): np.where(days == d)[0] for d in u_days}

        cand_sc = []
        cand_masks = []
        for k in (1, 2):
            log_pk = np.log(p_1d if k == 1 else p_2d)
            starts_iter = sorted(cand_days) if k == 1 else all_d_starts
            for d0 in starts_iter:
                if k == 1:
                    sl = day_to_slice[d0]
                else:
                    s1 = day_to_slice.get(d0, np.empty(0, dtype=int))
                    s2 = day_to_slice.get(d0 + 1, np.empty(0, dtype=int))
                    sl = np.concatenate([s1, s2])
                L = len(sl)
                if L < 2 or L > MAX_LEN:
                    continue
                tail_sc = (1.0 - TAIL_CAUSAL_WEIGHT) * lb[sl[-1]] + TAIL_CAUSAL_WEIGHT * lc[sl[-1]]
                tot = lb[sl[:-1]].sum() + tail_sc
                sc = tot + log_pk + log_len_k[k][L]
                cand_sc.append(sc)
                cand_masks.append(sl)

        if not cand_sc:
            continue
        cand_sc = np.asarray(cand_sc, dtype=np.float64)
        m_sc = float(np.max(cand_sc))
        if m_sc <= MIN_SCORE:
            continue

        n_acc_cards += 1
        map_preds[idx_orig[cand_masks[int(np.argmax(cand_sc))]]] = 1
        logZ = m_sc + np.log(np.sum(np.exp(cand_sc - m_sc)))
        weights = np.exp(cand_sc - logZ)
        for w, sl in zip(weights, cand_masks):
            if w > 1e-5:
                q_vals[idx_orig[sl]] += w

    final_preds = (q_vals >= Q_THRESHOLD).astype(np.int8)
    return final_preds, map_preds, q_vals, n_acc_cards


def main():
    print('=' * 75, flush=True)
    print('SPRINT 6 CHAMPION PIPELINE: REGIME-INVARIANT TRI-ENSEMBLE + CALENDAR-DAY DP', flush=True)
    print('=' * 75, flush=True)

    raw_path = os.path.join(WORK, 'raw.parquet')
    feat_path = os.path.join(WORK, 'feat.parquet')
    if not (os.path.exists(raw_path) and os.path.exists(feat_path)):
        print('[Sprint 6 Step 0] Building base caches (work/raw.parquet, work/feat.parquet)...', flush=True)
        import feats
        feats.main()

    df, X_full = build_sprint6_features(raw_path, feat_path)
    lab_mask = (df['is_test'] == 0).values
    test_mask = (df['is_test'] == 1).values

    # Fit cat_amt_zscore strictly on labeled training rows
    tr_stats = df.loc[lab_mask].groupby('category', observed=True)['amt'].agg(['mean', 'std'])
    mmap = tr_stats['mean'].to_dict()
    smap = tr_stats['std'].to_dict()
    X_full['cat_amt_zscore'] = ((df['amt'] - df['category'].map(mmap)) / df['category'].map(smap)).astype(np.float32)

    Xtr_bil = X_full.loc[lab_mask].reset_index(drop=True)
    ytr = df.loc[lab_mask, 'is_fraud'].values
    Xte_bil = X_full.loc[test_mask].reset_index(drop=True)

    causal_cols = [c for c in X_full.columns if c not in LOOKAHEAD_COLS]
    Xtr_cau = Xtr_bil[causal_cols]
    Xte_cau = Xte_bil[causal_cols]

    p_bilat = train_tri_ensemble(Xtr_bil, ytr, Xte_bil, 'bilat')
    p_causal = train_tri_ensemble(Xtr_cau, ytr, Xte_cau, 'causal')

    print('\n[Sprint 6 Stage 2] Fitting whole-UTC-calendar-day priors on training bursts...', flush=True)
    tr_df = df.loc[lab_mask, ['card_code', 'day', 'is_fraud']].copy()
    te_df = df.loc[test_mask].copy().reset_index(drop=True)
    p_1d, p_2d, log_len_k = fit_calendar_day_priors(tr_df)
    print(f'   P(1-day)={p_1d:.4f} | P(2-day)={p_2d:.4f}', flush=True)

    pi_tr = float(ytr.mean())
    llb = np.log(np.clip(p_bilat, 1e-9, 1 - 1e-9) / (1 - np.clip(p_bilat, 1e-9, 1 - 1e-9))) - np.log(pi_tr / (1 - pi_tr))
    llc = np.log(np.clip(p_causal, 1e-9, 1 - 1e-9) / (1 - np.clip(p_causal, 1e-9, 1 - 1e-9))) - np.log(pi_tr / (1 - pi_tr))

    final_preds, map_preds, q_vals, n_cards = decode_calendar_day_bayes(te_df, llb, llc, p_1d, p_2d, log_len_k)
    print(f'[Sprint 6 Stage 2] Cards accepted (score > {MIN_SCORE}): {n_cards:,}', flush=True)
    print(f'[Sprint 6 Stage 2] MAP flags: {int(map_preds.sum()):,} | Bayes q>={Q_THRESHOLD:.4f} flags: {int(final_preds.sum()):,}', flush=True)

    out_file = os.path.join(ROOT, 'subs', 'sub26_sprint6_calendar_dp_champion.csv')
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    SUB.build(te_df['ID'].values, final_preds.astype(float), 0.5, out_file, unix_time=te_df['unix_time'].values)
    print(f'[SUCCESS] Wrote submission to: {out_file}', flush=True)

    dl_path = os.path.expanduser('~/Downloads/sub26_sprint6_calendar_dp_champion.csv')
    if os.path.isdir(os.path.dirname(dl_path)):
        try:
            shutil.copyfile(out_file, dl_path)
            print(f'[SUCCESS] Synced submission to: {dl_path}', flush=True)
        except Exception as e:
            print(f'[WARNING] Could not sync to Downloads: {e}', flush=True)


if __name__ == '__main__':
    main()
