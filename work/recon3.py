import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
D='transaction-fraud-detection/'
tr=pd.read_csv(D+'fraudTrain.csv',dtype={'cc_num':str,'zip':str})
te=pd.read_csv(D+'fraudTest.csv',dtype={'cc_num':str,'zip':str})
tr['dt']=pd.to_datetime(tr.unix_time,unit='s'); te['dt']=pd.to_datetime(te.unix_time,unit='s')
print('train unix range',tr.dt.min(),tr.dt.max())
print('test  unix range',te.dt.min(),te.dt.max())
# check unix vs string time agreement in train
s=pd.to_datetime(tr.trans_date_trans_time,format='%Y-%m-%d %H:%M:%S')
print('train unix==string:',(tr.dt==s).mean())
s2=pd.to_datetime(te.trans_date_trans_time,format='%m/%d/%Y %H:%M')
print('test  unix(floor min)==string:',(te.dt.dt.floor("min")==s2).mean())
print('sorted by unix? train',tr.unix_time.is_monotonic_increasing,'test',te.unix_time.is_monotonic_increasing)
print('ID==row order train',(tr.ID.values==np.arange(len(tr))).all(),'test',(te.ID.values==np.arange(len(te))).all())

print('\n=== fraud rate per month (train)')
m=tr.groupby(tr.dt.dt.to_period('M')).is_fraud.agg(['size','sum','mean'])
print(m)
print('\n=== test rows per month')
print(te.groupby(te.dt.dt.to_period('M')).size())

print('\n=== fraud rate by category')
c=tr.groupby('category').is_fraud.agg(['size','sum','mean']).sort_values('mean',ascending=False)
print(c)
print('\n=== fraud rate by hour')
h=tr.groupby(tr.dt.dt.hour).is_fraud.agg(['size','sum','mean'])
print(h)
print('\n=== amt by class'); print(tr.groupby('is_fraud').amt.describe())
print('\n=== txn per card'); print(tr.groupby("cc_num").size().describe())
print('\n=== fraud per card (nonzero cards):', (tr.groupby("cc_num").is_fraud.sum()>0).sum(),'of',tr.cc_num.nunique())
print('\n=== test person not in train')
tr['pk']=tr['first']+'|'+tr['last']+'|'+tr['street']; te['pk']=te['first']+'|'+te['last']+'|'+te['street']
newp=set(te.pk)-set(tr.pk); print(newp, 'rows:', te.pk.isin(newp).sum())
print('\n=== merchant/job/city overlap')
for col in ['merchant','job','city','state','zip','category']:
    a=set(tr[col]); b=set(te[col]); print(col,'train',len(a),'test',len(b),'test-new',len(b-a),'rows w/ new', te[col].isin(b-a).sum())
