import sys; sys.path.insert(0,'work')
import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
df = pd.read_parquet('work/base.parquet')
tr = df[df.is_test==0].copy()
tr['half']=pd.Series(np.where(tr.ym<='2024-06','1_H1-24',np.where(tr.ym<='2024-12','2_H2-24','3_H1-25')),index=tr.index)
tr['card_s']=tr.card.astype(str)

def xt(idx):
    g=tr.groupby([idx,'half'],observed=True).is_fraud.mean().unstack()
    return (g*100).round(3)
print('=== fraud % by hour x half (groupby)'); print(xt('hour'))
print('\n=== fraud % by category x half'); print(xt('category'))
print('\n=== sanity: overall by half'); print(tr.groupby('half').is_fraud.agg(['size','sum','mean']))

print('\n=== fraud-card overlap across halves (explicit sets)')
s={k:set(v) for k,v in tr[tr.is_fraud==1].groupby('half').card_s.unique().items()}
for k in sorted(s): print(k,'n_fraud_cards',len(s[k]))
ks=sorted(s)
for i in range(len(ks)):
    for j in range(i+1,len(ks)):
        print(f'{ks[i]} & {ks[j]}: {len(s[ks[i]]&s[ks[j]])}')
print('union',len(set().union(*s.values())),'total cards',tr.card_s.nunique())

print('\n=== per-card fraud: how concentrated in time?')
f=tr[tr.is_fraud==1].copy()
f['dt']=pd.to_datetime(f.unix_time,unit='s')
g=f.groupby('card_s').dt.agg(['min','max','size'])
g['span_days']=(g['max']-g['min']).dt.total_seconds()/86400
print(g.span_days.describe())
print('cards with fraud span < 30 days:',(g.span_days<30).mean().round(3))
print('n fraud per card:'); print(g['size'].describe())
