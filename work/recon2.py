import pandas as pd, numpy as np
D='transaction-fraud-detection/'
tr=pd.read_csv(D+'fraudTrain.csv',dtype={'cc_num':str,'zip':str})
te=pd.read_csv(D+'fraudTest.csv',dtype={'cc_num':str,'zip':str})

# does person identity map 1:1 to cc_num in train?
for keys in [['first','last'],['first','last','street'],['first','last','street','dob'],['street','zip'],['first','last','dob']]:
    g=tr.groupby(keys,observed=True).cc_num.nunique()
    k2=tr.groupby('cc_num',observed=True)[keys].nunique().max().to_dict()
    print(keys,'-> cc per key: max',g.max(),'nkeys',len(g),'| per cc nunique of keys:',k2)

print('\n--- test persons vs train persons (first,last,street)')
kt=set(map(tuple,tr[['first','last','street']].drop_duplicates().values))
ke=set(map(tuple,te[['first','last','street']].drop_duplicates().values))
print('train persons',len(kt),'test persons',len(ke),'test in train',len(ke&kt),'test only',len(ke-kt))

print('\n--- can we recover cc_num via sci-notation prefix match?')
# build map from train cc_num -> person
tr['pkey']=tr['first']+'|'+tr['last']+'|'+tr['street']
te['pkey']=te['first']+'|'+te['last']+'|'+te['street']
m=tr.groupby('pkey').cc_num.agg(lambda s:s.iloc[0])
te['cc_rec']=te.pkey.map(m)
print('test rows with recovered cc:',te.cc_rec.notna().sum(),'/',len(te))
# verify sci notation consistency
sub=te[te.cc_rec.notna() & te.cc_num.str.contains('E',na=False)].head(200000).copy()
def sci_ok(a,b):
    try: return abs(float(a)-float(b))/float(b) < 1e-5
    except: return False
ok=[sci_ok(a,b) for a,b in zip(sub.cc_num,sub.cc_rec)]
print('sci-notation matches recovered cc_num:',np.mean(ok),'of',len(ok))

print('\n--- dates')
trd=pd.to_datetime(tr.trans_date_trans_time,format='%Y-%m-%d %H:%M:%S')
ted=pd.to_datetime(te.trans_date_trans_time,format='%m/%d/%Y %H:%M',errors='coerce')
print('train range',trd.min(),trd.max())
print('test range',ted.min(),ted.max(),'unparsed',ted.isna().sum())
print('test time-of-day: distinct minutes', ted.dt.minute.nunique(), 'distinct sec? n/a')
print('train sec nunique',trd.dt.second.nunique())
print('\n--- unix_time vs parsed (offset check)')
print('train: unix_time - epoch of trans time (first 3):')
print((tr.unix_time.head(3).values - (trd.head(3).astype('int64')//10**9).values))
print('test:',(te.unix_time.head(3).values - (ted.head(3).astype('int64')//10**9).values))
