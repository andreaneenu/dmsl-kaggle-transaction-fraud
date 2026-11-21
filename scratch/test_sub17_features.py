"""Benchmark new candidate features for sub17 on Fold B."""
import os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'work')
sys.path.insert(0, WORK)

import common as C
import window_opt as W_OPT

raw = pd.read_parquet(os.path.join(WORK, 'raw.parquet'))
feat_df = pd.read_parquet(os.path.join(WORK, 'feat.parquet'))

df = raw.copy().reset_index(drop=True)
df['card_code'] = df['card'].cat.codes.values

print(f'Building bilateral & 48h lookahead features...')
t0 = time.time()
order = np.lexsort((df.unix_time.values, df.card_code.values))
inv = np.empty_like(order); inv[order] = np.arange(len(order))

tt = df.unix_time.values[order]
aa = df.amt.values[order]
cc = df.card_code.values[order]
cat_codes = df.category.astype('category').cat.codes.to_numpy(np.int16)[order]
is_net = df.category.str.endswith('_net').astype(np.int8).values[order]
hour = ((tt % 86400) // 3600).astype(np.int8)
is_night = ((hour >= 22) | (hour <= 6)).astype(np.int8)

lat = np.radians(df.merch_lat.values[order])
lon = np.radians(df.merch_long.values[order])

uniq = np.unique(cc)
starts = np.searchsorted(cc, uniq, 'left')
ends = np.searchsorted(cc, uniq, 'right')

N = len(df)
t_to_next = np.full(N, 86400.0 * 30, dtype=np.float32)
next_amt = np.zeros(N, dtype=np.float32)
next_cat = np.full(N, -1, dtype=np.int16)
same_cat_as_next = np.zeros(N, dtype=np.int8)
second_next_amt = np.zeros(N, dtype=np.float32)
second_next_cat = np.full(N, -1, dtype=np.int16)
t_to_second_next = np.full(N, 86400.0 * 30, dtype=np.float32)
speed_to_next = np.zeros(N, dtype=np.float32)

lead_cnt_1h = np.zeros(N, dtype=np.float32)
lead_sum_1h = np.zeros(N, dtype=np.float32)
lead_max_amt_1h = np.zeros(N, dtype=np.float32)

lead_cnt_6h = np.zeros(N, dtype=np.float32)
lead_sum_6h = np.zeros(N, dtype=np.float32)
lead_max_amt_6h = np.zeros(N, dtype=np.float32)
lead_night_cnt_6h = np.zeros(N, dtype=np.float32)
lead_net_cnt_6h = np.zeros(N, dtype=np.float32)
lead_net_sum_6h = np.zeros(N, dtype=np.float32)

lead_cnt_24h = np.zeros(N, dtype=np.float32)
lead_max_amt_24h = np.zeros(N, dtype=np.float32)
lead_net_cnt_24h = np.zeros(N, dtype=np.float32)
lead_net_sum_24h = np.zeros(N, dtype=np.float32)

lead_cnt_48h = np.zeros(N, dtype=np.float32)
lead_max_amt_48h = np.zeros(N, dtype=np.float32)

R_EARTH = 6371.0 # km

for u, a, b in zip(uniq, starts, ends):
    ct = tt[a:b]
    ca = aa[a:b]
    ccat = cat_codes[a:b]
    cnet = is_net[a:b]
    cnight = is_night[a:b]
    clat = lat[a:b]
    clon = lon[a:b]
    m = len(ct)
    if m <= 1: continue
    
    dt = ct[1:] - ct[:-1]
    t_to_next[a:b-1] = dt
    next_amt[a:b-1] = ca[1:]
    next_cat[a:b-1] = ccat[1:]
    same_cat_as_next[a:b-1] = (ccat[:-1] == ccat[1:]).astype(np.int8)
    
    # haversine speed to next
    dlat = clat[1:] - clat[:-1]
    dlon = clon[1:] - clon[:-1]
    h_a = np.sin(dlat / 2.0)**2 + np.cos(clat[:-1]) * np.cos(clat[1:]) * np.sin(dlon / 2.0)**2
    dist_km = 2.0 * R_EARTH * np.arcsin(np.clip(np.sqrt(h_a), 0, 1))
    hours = np.maximum(dt / 3600.0, 1.0 / 3600.0) # at least 1 second
    speed_to_next[a:b-1] = dist_km / hours
    
    if m > 2:
        second_next_amt[a:b-2] = ca[2:]
        second_next_cat[a:b-2] = ccat[2:]
        t_to_second_next[a:b-2] = ct[2:] - ct[:-2]
        
    for i in range(m):
        t_cur = ct[i]
        # 1h
        j1 = np.searchsorted(ct, t_cur + 3600, side='right')
        lead_cnt_1h[a + i] = j1 - i - 1
        lead_sum_1h[a + i] = ca[i+1:j1].sum()
        if j1 > i + 1: lead_max_amt_1h[a + i] = ca[i+1:j1].max()
        # 6h
        j6 = np.searchsorted(ct, t_cur + 21600, side='right')
        lead_cnt_6h[a + i] = j6 - i - 1
        lead_sum_6h[a + i] = ca[i+1:j6].sum()
        lead_night_cnt_6h[a + i] = cnight[i+1:j6].sum()
        lead_net_cnt_6h[a + i] = cnet[i+1:j6].sum()
        lead_net_sum_6h[a + i] = (ca[i+1:j6] * cnet[i+1:j6]).sum()
        if j6 > i + 1: lead_max_amt_6h[a + i] = ca[i+1:j6].max()
        # 24h
        j24 = np.searchsorted(ct, t_cur + 86400, side='right')
        lead_cnt_24h[a + i] = j24 - i - 1
        lead_net_cnt_24h[a + i] = cnet[i+1:j24].sum()
        lead_net_sum_24h[a + i] = (ca[i+1:j24] * cnet[i+1:j24]).sum()
        if j24 > i + 1: lead_max_amt_24h[a + i] = ca[i+1:j24].max()
        # 48h
        j48 = np.searchsorted(ct, t_cur + 172800, side='right')
        lead_cnt_48h[a + i] = j48 - i - 1
        if j48 > i + 1: lead_max_amt_48h[a + i] = ca[i+1:j48].max()

print(f'Done feature calculation in {time.time()-t0:.1f}s')

exp_df = pd.DataFrame({
    't_to_next': t_to_next[inv],
    'next_amt': next_amt[inv],
    'next_cat': next_cat[inv],
    'same_cat_as_next': same_cat_as_next[inv],
    'speed_to_next': speed_to_next[inv],
    'second_next_amt': second_next_amt[inv],
    'second_next_cat': second_next_cat[inv],
    't_to_second_next': t_to_second_next[inv],
    'lead_cnt_1h': lead_cnt_1h[inv],
    'lead_sum_1h': lead_sum_1h[inv],
    'lead_max_amt_1h': lead_max_amt_1h[inv],
    'lead_cnt_6h': lead_cnt_6h[inv],
    'lead_sum_6h': lead_sum_6h[inv],
    'lead_max_amt_6h': lead_max_amt_6h[inv],
    'lead_night_cnt_6h': lead_night_cnt_6h[inv],
    'lead_net_cnt_6h': lead_net_cnt_6h[inv],
    'lead_net_sum_6h': lead_net_sum_6h[inv],
    'lead_cnt_24h': lead_cnt_24h[inv],
    'lead_max_amt_24h': lead_max_amt_24h[inv],
    'lead_net_cnt_24h': lead_net_cnt_24h[inv],
    'lead_net_sum_24h': lead_net_sum_24h[inv],
    'lead_cnt_48h': lead_cnt_48h[inv],
    'lead_max_amt_48h': lead_max_amt_48h[inv],
    'log_gap_ratio': np.log1p(t_to_next[inv]) - np.log1p(feat_df['t_since_prev'].values),
    'ratio_amt_to_next': np.log1p(df.amt.values) - np.log1p(next_amt[inv]),
    'ratio_amt_to_max6h': np.log1p(df.amt.values) - np.log1p(lead_max_amt_6h[inv]),
    'ratio_amt_to_max48h': np.log1p(df.amt.values) - np.log1p(lead_max_amt_48h[inv]),
})

base_cols = [c for c in feat_df.columns if c not in ['ID', 'is_fraud', 'is_test', 'card', 'ym']]
X_full = pd.concat([feat_df[base_cols].reset_index(drop=True), exp_df], axis=1)
print(f'Total features: {X_full.shape[1]}')

# Evaluate on Fold B (H1 2024 train -> H2 2024 validation)
ym = feat_df['ym'].values
train_mask = (ym >= '2024-01') & (ym <= '2024-06') & (df.is_test == 0)
val_mask = (ym >= '2024-07') & (ym <= '2024-12') & (df.is_test == 0)

Xtr = X_full[train_mask].reset_index(drop=True)
ytr = df.loc[train_mask, 'is_fraud'].values
Xva = X_full[val_mask].reset_index(drop=True)
yva = df.loc[val_mask, 'is_fraud'].values

print(f'Fold B Train: {Xtr.shape} ({ytr.sum()} pos) | Val: {Xva.shape} ({yva.sum()} pos)')

params = dict(
    objective='binary',
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=4,
    verbose=-1,
    seed=42,
    feature_fraction_seed=43,
    bagging_seed=44
)

dtr = lgb.Dataset(Xtr, ytr)
dva = lgb.Dataset(Xva, yva, reference=dtr)
m = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
              callbacks=[lgb.early_stopping(50, verbose=False)])

p_val = m.predict(Xva)
pr_auc = average_precision_score(yva, p_val)
roc_auc = roc_auc_score(yva, p_val)
thr, max_u, curve = C.sweep_threshold(yva, p_val)
best_row = curve.loc[curve.util.idxmax()]
print(f'\n--- FOLD B TREE LEVEL BENCHMARK ---')
print(f'PR-AUC: {pr_auc:.5f} | ROC-AUC: {roc_auc:.5f}')
print(f'Tree Utility: {max_u:,.0f} | Thr: {thr:.4f} | TP: {int(best_row.tp)} | FN: {int(best_row.fn)} | FP: {int(best_row.fp)}')

# Top 15 features by gain
imp = pd.Series(m.feature_importance('gain'), index=X_full.columns).sort_values(ascending=False)
print('\nTop 15 features in Seed 42 by Gain:')
print((imp.head(15) / imp.sum() * 100).round(2).to_string())

# Stage 2 Semi-Markov on Fold B
print('\n--- FOLD B STAGE 2 SEMI-MARKOV BENCHMARK ---')
pri = W_OPT.fit_priors(df.loc[train_mask, 'unix_time'].values, ytr,
                       df.loc[train_mask, 'card_code'].values, smooth=0.1)
pi_tr = ytr.mean()
pc = np.clip(p_val, 1e-9, 1 - 1e-9)
loglr = np.log(pc / (1 - pc)) - np.log(pi_tr / (1 - pi_tr))

df_val = df[val_mask].reset_index(drop=True)
res, order, inv, uniq, starts, ends = W_OPT.window_scores(
    df_val.unix_time.values, loglr, df_val.card_code.values, pri)

for ms in [2.0, 5.0, 10.0]:
    pred_w = W_OPT.apply_threshold(res, order, inv, uniq, starts, ends, len(df_val), ms)
    u_w = C.utility(yva, pred_w)
    tp_w = int(((yva == 1) & (pred_w == 1)).sum())
    fn_w = int(((yva == 1) & (pred_w == 0)).sum())
    fp_w = int(((yva == 0) & (pred_w == 1)).sum())
    print(f'MIN_SCORE={ms:4.1f} | Window Utility: {u_w:,.0f} | TP: {tp_w} | FN: {fn_w} | FP: {fp_w} | Flags: {pred_w.sum()}')
