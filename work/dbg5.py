import sys; sys.path.insert(0,'work')
import pandas as pd, numpy as np
np.set_printoptions(linewidth=250,suppress=True)
df = pd.read_parquet('work/base.parquet')
ym_all=df.ym.values; hour=df.hour.values; isf=df.is_fraud.values; istest=df.is_test.values
months=sorted(set(ym_all))
print('ROW COUNTS by hour (rows) x month (cols).  * = test months')
hdr='hr  '+' '.join(f'{m[2:]:>7s}' for m in months); print(hdr)
cnt=np.zeros((24,len(months)),dtype=int); frd=np.zeros((24,len(months)),dtype=int)
for j,m in enumerate(months):
    mm=ym_all==m
    for h in range(24):
        s=mm&(hour==h); cnt[h,j]=s.sum(); frd[h,j]=(isf[s]==1).sum()
for h in range(24):
    print(f'{h:2d}  '+' '.join(f'{cnt[h,j]:7d}' for j in range(len(months))))
print('\nTEST months are:',[m for m in months if istest[ym_all==m][0]==1])
print('\nFRAUD COUNTS by hour x month (train only; test = -1 labels)')
print(hdr)
for h in range(24):
    print(f'{h:2d}  '+' '.join(f'{frd[h,j]:7d}' for j in range(len(months))))
print('\nFRAUD %% by hour x month')
print(hdr)
for h in range(24):
    print(f'{h:2d}  '+' '.join((f'{100*frd[h,j]/cnt[h,j]:7.2f}' if cnt[h,j]>0 and istest[ym_all==months[j]][0]==0 else '      .') for j in range(len(months))))
