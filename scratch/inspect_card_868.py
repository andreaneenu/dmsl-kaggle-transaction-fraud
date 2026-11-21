import pandas as pd, numpy as np
df = pd.read_parquet('work/feat.parquet')
te = df[df.is_test == 1].reset_index(drop=True)
s09 = pd.read_csv('subs/sub09_window_smooth01_min20.csv')
s12 = pd.read_csv('subs/sub12_bilateral_sprint3.csv')
p_new = np.load('work/p_test_bilateral_sprint3.npy')
te['p_new'] = p_new

te_868 = te[te.card_code == 868].sort_values('unix_time').reset_index(drop=True)
fl_09 = s09.loc[te.card_code == 868].reset_index(drop=True)['is_fraud'].values
fl_12 = s12.loc[te.card_code == 868].reset_index(drop=True)['is_fraud'].values

idx_09 = np.flatnonzero(fl_09 == 1)
print(f'Card 868 in sub09: {len(idx_09)} flags (idxs {idx_09[0]} to {idx_09[-1]})')
idx_12 = np.flatnonzero(fl_12 == 1)
print(f'Card 868 in sub12: {len(idx_12)} flags (idxs {idx_12[0]} to {idx_12[-1]})')

start = max(0, idx_09[0] - 2)
end = min(len(te_868), idx_09[-1] + 3)

for k in range(start, end):
    f09 = fl_09[k]
    f12 = fl_12[k]
    row = te_868.iloc[k]
    gap = (te_868.iloc[k].unix_time - te_868.iloc[k-1].unix_time)/3600.0 if k > 0 else 0
    print(f'k={k:2d} | s09={f09} s12={f12} | ID {row.ID:6d} (+{gap:4.1f}h) amt=${row.amt:7.2f} p={row.p_new:.5f} cat={row.category}')
