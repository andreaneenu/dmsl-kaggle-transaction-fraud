import sys; sys.path.insert(0,'work')
import pandas as pd, numpy as np, lightgbm as lgb, os
from sklearn.metrics import roc_auc_score, average_precision_score
from common import sweep_threshold, FOLDS

df = pd.read_parquet('work/base.parquet')
ym = df.ym.values
def split(fold):
    f=FOLDS[fold]
    mtr=(ym>=f['train'][0])&(ym<=f['train'][1])&(df.is_test.values==0)
    mva=(ym>=f['valid'][0])&(ym<=f['valid'][1])&(df.is_test.values==0)
    return mtr,mva

ALL=['amt','log_amt','category','gender','city_pop','log_city_pop','hour','dow','month','age','dist_km']
NOMONTH=[c for c in ALL if c!='month']

for fold in ['A','B']:
    mtr,mva=split(fold)
    y=df.loc[mva,'is_fraud'].values
    print(f'\n########## FOLD {fold}  ntr={mtr.sum()} nva={mva.sum()} pos={y.sum()}')
    # single-feature sanity: raw amt and hour as rankers
    print('  AUC(amt alone)      ', round(roc_auc_score(y, df.loc[mva,'amt'].values),4))
    isnight = df.loc[mva,'hour'].isin([22,23,0,1,2,3]).astype(int).values
    print('  AUC(night alone)    ', round(roc_auc_score(y, isnight),4))
    combo = df.loc[mva,'amt'].values*isnight
    print('  AUC(amt*night)      ', round(roc_auc_score(y, combo),4))
    for feats,name in [(ALL,'with month'),(NOMONTH,'no month')]:
        for met in ['auc','average_precision']:
            p=dict(objective='binary',metric=met,verbosity=-1,seed=42,
                   learning_rate=0.05,num_leaves=63,min_data_in_leaf=100,
                   feature_fraction=0.9,bagging_fraction=0.9,bagging_freq=1,
                   lambda_l2=1.0,num_threads=os.cpu_count())
            dtr=lgb.Dataset(df.loc[mtr,feats],df.loc[mtr,'is_fraud'].values)
            dva=lgb.Dataset(df.loc[mva,feats],y,reference=dtr)
            m=lgb.train(p,dtr,2000,valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100,verbose=False)])
            pr=m.predict(df.loc[mva,feats],num_iteration=m.best_iteration)
            thr,u,_=sweep_threshold(y,pr)
            print(f'  {name:11s} es={met:18s} iter={m.best_iteration:4d} auc={roc_auc_score(y,pr):.4f} '
                  f'pr={average_precision_score(y,pr):.4f} thr={thr:.4f} util={u:>10,.0f} u/f={u/y.sum():7.2f}')
