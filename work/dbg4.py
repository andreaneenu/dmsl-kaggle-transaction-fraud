import sys; sys.path.insert(0,'work')
import pandas as pd, numpy as np
df = pd.read_parquet('work/base.parquet')
tr = df[df.is_test==0].copy()
half = np.where(tr.ym.values<='2024-06','1_H1-24',np.where(tr.ym.values<='2024-12','2_H2-24','3_H1-25'))
hour = tr.hour.values; isf = tr.is_fraud.values
print('MANUAL numpy cell check (hour x half fraud %):')
for h in [0,3,10,16,22,23]:
    row=[]
    for p in ['1_H1-24','2_H2-24','3_H1-25']:
        m=(hour==h)&(half==p); row.append(f'{isf[m].mean()*100:7.3f}')
    print(f'  hour {h:2d}: '+' '.join(row))
print('\npandas groupby+unstack same cells:')
g=tr.assign(half=half).groupby(['hour','half'],observed=True).is_fraud.mean().unstack()*100
print(g.loc[[0,3,10,16,22,23]].round(3))
print('\npandas groupby long-form (no unstack), hour=0:')
gl=tr.assign(half=half).groupby(['hour','half'],observed=True).is_fraud.agg(['size','sum','mean'])
print(gl.loc[0])
print('pandas version', pd.__version__, 'numpy', np.__version__)
