import sys; sys.path.insert(0,'work')
import pandas as pd, numpy as np
df = pd.read_parquet('work/base.parquet')
df['card_s']=df.card.astype(str)
# For a few months, is the active window the same for every card?
for m in ['2024-02','2025-03','2025-07','2025-11']:
    sub=df[df.ym==m]
    # per card, which hours are active
    pc=sub.groupby('card_s').hour.agg(lambda s: tuple(sorted(set(s))))
    # summarize: min/max active hour per card
    lo=sub.groupby('card_s').hour.min(); hi=sub.groupby('card_s').hour.max()
    print(f'\n{m}: ncards={len(lo)}  hour-min distribution {lo.value_counts().head(5).to_dict()}')
    print(f'        hour-max distribution {hi.value_counts().head(5).to_dict()}')
    # dominant hour set across cards
    print('        n distinct active-hour-sets across cards:', pc.nunique())
    # fraction of each card's rows in hours 0-11
    fr=sub.groupby('card_s').hour.apply(lambda s:(s<12).mean())
    print(f'        share of rows in hours 0-11 per card: min={fr.min():.3f} med={fr.median():.3f} max={fr.max():.3f}')

print('\n=== Is the drift smooth in time? share of rows in hours 0-11, by month')
g=df.groupby('ym').apply(lambda d:(d.hour<12).mean(),include_groups=False)
for k,v in g.items(): print(' ',k,f'{v:.4f}', '(test)' if df[df.ym==k].is_test.iloc[0]==1 else '')

print('\n=== fraud share in hours 0-11 by month (train)')
t=df[df.is_test==0]
g2=t[t.is_fraud==1].groupby('ym').apply(lambda d:(d.hour<12).mean(),include_groups=False)
for k,v in g2.items(): print(' ',k,f'{v:.4f}')

print('\n=== Check: within a month, is fraud hour profile ~uniform-nocturnal in UTC?')
for m in ['2024-02','2024-09','2025-03']:
    s=t[(t.ym==m)&(t.is_fraud==1)]
    print(' ',m,'frauds',len(s),'hour hist',np.bincount(s.hour,minlength=24).tolist())
