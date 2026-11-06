import sys, os; sys.path.insert(0,'work')
import pandas as pd, numpy as np
from harness import run

df = pd.read_parquet('work/base.parquet')
FEATS = ['amt','log_amt','category','gender','city_pop','log_city_pop',
         'hour','dow','month','age','dist_km']
P = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
         feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
         lambda_l2=1.0)
rep,_ = run(df, FEATS, P, 'S2-baseline-lgb', notes='Step2 simple features')
