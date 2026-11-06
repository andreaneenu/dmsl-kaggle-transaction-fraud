"""Load raw CSVs, recover card identity, build base (Step 2) features.
Caches to work/base.parquet."""
import numpy as np, pandas as pd, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import D, WORK

CACHE = os.path.join(WORK, 'base.parquet')
RAW   = os.path.join(WORK, 'raw.parquet')

def _load_raw():
    if os.path.exists(RAW):
        return pd.read_parquet(RAW)
    dt = {'cc_num': str, 'zip': str}
    tr = pd.read_csv(D+'fraudTrain.csv', dtype=dt)
    te = pd.read_csv(D+'fraudTest.csv',  dtype=dt)
    tr['is_test'] = 0; te['is_test'] = 1; te['is_fraud'] = -1
    df = pd.concat([tr, te], ignore_index=True)

    # --- card identity: (first,last,street) is 1:1 with cc_num in train.
    # test cc_num is Excel-mangled to scientific notation, so rebuild the key.
    df['card'] = (df['first'] + '|' + df['last'] + '|' + df['street']).astype('category')

    # --- dob: train is YYYY-MM-DD, test is M/D/YYYY. Parse per source.
    dob = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
    m = df.is_test == 0
    dob[m]  = pd.to_datetime(df.loc[m, 'dob'], format='%Y-%m-%d')
    dob[~m] = pd.to_datetime(df.loc[~m, 'dob'], format='%m/%d/%Y')
    df['dob_dt'] = dob
    assert df.dob_dt.notna().all()

    # --- unix_time is exact & second-resolution in BOTH files; string ts is not.
    df['dt'] = pd.to_datetime(df.unix_time, unit='s')

    # stable chronological order; ties broken by original ID
    df = df.sort_values(['unix_time', 'ID'], kind='mergesort').reset_index(drop=True)
    df.to_parquet(RAW, index=False)
    return df

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def build_base(df):
    out = pd.DataFrame(index=df.index)
    out['amt']      = df.amt.astype('float32')
    out['log_amt']  = np.log1p(df.amt).astype('float32')
    out['category'] = df.category.astype('category')
    out['gender']   = (df.gender == 'M').astype('int8')
    out['city_pop'] = df.city_pop.astype('float32')
    out['log_city_pop'] = np.log1p(df.city_pop).astype('float32')
    out['hour']     = df.dt.dt.hour.astype('int8')
    out['dow']      = df.dt.dt.dayofweek.astype('int8')
    out['month']    = df.dt.dt.month.astype('int8')
    out['day']      = df.dt.dt.day.astype('int8')
    out['age']      = ((df.dt - df.dob_dt).dt.days / 365.25).astype('float32')
    out['dist_km']  = haversine(df.lat.values, df['long'].values,
                                df.merch_lat.values, df.merch_long.values).astype('float32')
    return out

def main():
    df = _load_raw()
    base = build_base(df)
    keep = df[['ID', 'is_test', 'is_fraud', 'unix_time', 'card']].copy()
    keep['ym'] = df.dt.dt.strftime('%Y-%m')
    out = pd.concat([keep.reset_index(drop=True), base.reset_index(drop=True)], axis=1)
    out.to_parquet(CACHE, index=False)
    print('wrote', CACHE, out.shape)
    print(out.dtypes)
    print(out.groupby('is_test').size())

if __name__ == '__main__':
    main()
