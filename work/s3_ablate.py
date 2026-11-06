import sys; sys.path.insert(0, 'work')
import pandas as pd, numpy as np
from harness import run
import groups as G

df = pd.read_parquet('work/feat.parquet')
P = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0)

SETS = {
    'A_simple':            G.SIMPLE,
    'B_simple+regime':     G.SIMPLE + G.REGIME,
    'C_simple+card':       G.SIMPLE + G.CARD,
    'D_simple+regime+card': G.SIMPLE + G.REGIME + G.CARD,
    'E_all':               G.SIMPLE + G.REGIME + G.CARD + G.FREQ + G.CATS,
    'F_all_no_identity':   [c for c in G.SIMPLE + G.REGIME + G.CARD + G.FREQ + G.CATS
                            if c not in G.IDENTITY],
}
res = {}
for name, feats in SETS.items():
    feats = list(dict.fromkeys(feats))
    rep, _ = run(df, feats, P, f'S3-{name}', notes='step3 ablation, es=PR-AUC')
    res[name] = rep.util_per_fraud.mean()
print('\n===== SUMMARY mean util/fraud (higher better; max 50, all-zeros -100)')
for k, v in sorted(res.items(), key=lambda kv: -kv[1]):
    print(f'  {k:24s} {v:9.3f}')
