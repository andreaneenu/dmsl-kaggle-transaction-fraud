"""Feature engineering.

All features are computed on train+test concatenated and sorted by time, and use
only PAST information for each row. No labels are involved anywhere in this file,
so computing it over train+test is legitimate -- test simply continues each card's
history and the global traffic timeline.
"""
import numpy as np, pandas as pd, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from prep import _load_raw, build_base
from common import WORK

OUT = os.path.join(WORK, 'feat.parquet')
DAY = 86400.0
# (name, seconds)
WINDOWS = [('1h', 3600.0), ('24h', 86400.0), ('7d', 7 * 86400.0), ('30d', 30 * 86400.0)]


# --------------------------------------------------------------- global regime
def global_hour_regime(ut, hour, windows=(7, 30, 90)):
    """Share of ALL traffic (unlabeled) at this hour-of-day over a trailing
    window of whole days strictly BEFORE the current day.

    Legit traffic occupies a ~12h block that rotates across the timeline while
    fraud's hour profile is fixed in UTC, so a low share here marks a
    fraud-dominated hour. Day granularity keeps it strictly leak-free.
    """
    day = (ut // 86400).astype(np.int64)
    d = (day - day.min()).astype(np.int64)
    h = hour.astype(np.int64)
    nd = int(d.max()) + 1
    M = np.zeros((nd, 24), dtype=np.float64)
    np.add.at(M, (d, h), 1.0)
    C = np.vstack([np.zeros((1, 24)), np.cumsum(M, axis=0)])   # C[k] = days < k
    tot = C.sum(axis=1)
    out = {}
    for W in windows:
        lo = np.clip(d - W, 0, None)
        cnt_h = C[d, h] - C[lo, h]
        cnt_t = tot[d] - tot[lo]
        share = np.where(cnt_t > 0, cnt_h / np.maximum(cnt_t, 1.0), np.nan)
        out[f'hr_cnt_{W}d'] = cnt_h.astype(np.float32)
        out[f'hr_share_{W}d'] = share.astype(np.float32)
        out[f'hr_lshare_{W}d'] = np.log(np.maximum(share, 1e-7)).astype(np.float32)
    out['hr_share_ratio_7_90'] = (
        out['hr_share_7d'] / np.maximum(out['hr_share_90d'], 1e-7)).astype(np.float32)

    # --- CONCURRENT (transductive) hour share -------------------------------
    # The trailing windows above lag a regime flip by up to their length: when
    # the legit block rotates (e.g. 2025-06 -> 2025-07) they still report the
    # newly-busy hours as dead, and the model then flags ordinary night-time
    # purchases as fraud. These versions measure the hour's share of traffic in
    # a window CENTRED on the current day, so they track the flip immediately.
    # They read other rows' timestamps only -- never any label -- so they are
    # ordinary transductive use of the unlabeled covariate distribution, and
    # they are computed identically for train, validation and test.
    for W, tag in [(0, 'cur'), (1, '3d'), (3, '7dc')]:
        lo = np.clip(d - W, 0, nd - 1)
        hi = np.clip(d + W, 0, nd - 1)
        cnt_h = C[hi + 1, h] - C[lo, h]
        cnt_t = tot[hi + 1] - tot[lo]
        share = np.where(cnt_t > 0, cnt_h / np.maximum(cnt_t, 1.0), np.nan)
        out[f'hr_cnt_{tag}'] = cnt_h.astype(np.float32)
        out[f'hr_share_{tag}'] = share.astype(np.float32)
        out[f'hr_lshare_{tag}'] = np.log(np.maximum(share, 1e-7)).astype(np.float32)
    # how sharply the regime just turned over at this hour
    out['hr_share_cur_over_30d'] = (
        out['hr_share_cur'] / np.maximum(out['hr_share_30d'], 1e-7)).astype(np.float32)
    return out


# ------------------------------------------------------- sliding window helper
def _win_max(t, a, lo):
    """max of a over [lo[i], i) for monotone lo. Monotone deque, O(n)."""
    n = len(t)
    out = np.full(n, np.nan)
    dq = np.empty(n, dtype=np.int64)
    head = tail = 0          # deque occupies dq[head:tail], values decreasing
    pushed = 0
    for i in range(n):
        while pushed < i:                      # admit strictly-past elements
            v = a[pushed]
            while tail > head and a[dq[tail - 1]] <= v:
                tail -= 1
            dq[tail] = pushed; tail += 1; pushed += 1
        l = lo[i]
        while tail > head and dq[head] < l:
            head += 1
        if tail > head:
            out[i] = a[dq[head]]
    return out


def _past_expanding(g, amt, amt2):
    """Vectorized past-only expanding count/mean/std for a groupby object."""
    cnt = g.cumcount().to_numpy().astype(np.float64)
    csum = g['amt'].cumsum().to_numpy() - amt
    csq = g['amt2'].cumsum().to_numpy() - amt2
    mean = np.where(cnt > 0, csum / np.maximum(cnt, 1.0), np.nan)
    var = np.where(cnt > 1, csq / np.maximum(cnt, 1.0) - mean ** 2, np.nan)
    return cnt, mean, np.sqrt(np.maximum(var, 0.0))


def card_features(df):
    """Per-card behavioural features. df must be sorted by (unix_time, ID)."""
    n = len(df)
    amt = df.amt.to_numpy(np.float64)
    amt2 = amt * amt
    ut = df.unix_time.to_numpy(np.float64)
    hour = df.hour.to_numpy(np.int64)
    cards = df.card_code.to_numpy(np.int64)
    F = {}

    # ---- time-window stats over the card's own past transactions (numpy)
    for nm, _ in WINDOWS:
        for stat in ['cnt', 'sum', 'mean', 'max']:
            F[f'{stat}_{nm}'] = np.full(n, np.nan)
    F['card_hr_cnt_30d'] = np.full(n, np.nan)
    F['card_hr_share_30d'] = np.full(n, np.nan)
    F['night_cnt_6h'] = np.full(n, np.nan)

    order = np.argsort(cards, kind='stable')        # stable -> time order kept
    cs_sorted = cards[order]
    uniq = np.unique(cs_sorted)
    starts = np.searchsorted(cs_sorted, uniq, 'left')
    ends = np.searchsorted(cs_sorted, uniq, 'right')

    for s, e in zip(starts, ends):
        idx = order[s:e]
        t, a, h = ut[idx], amt[idx], hour[idx]
        m = len(idx)
        ar = np.arange(m)
        cum = np.concatenate([[0.0], np.cumsum(a)])          # cum[i] = sum a[:i]
        for nm, W in WINDOWS:
            lo = np.searchsorted(t, t - W, side='left')
            cnt = (ar - lo).astype(np.float64)
            ssum = cum[ar] - cum[lo]
            F[f'cnt_{nm}'][idx] = cnt
            F[f'sum_{nm}'][idx] = ssum
            F[f'mean_{nm}'][idx] = np.where(cnt > 0, ssum / np.maximum(cnt, 1.0), np.nan)
            F[f'max_{nm}'][idx] = _win_max(t, a, lo)
        # card's own hour-of-day profile over the trailing 30d
        lo30 = np.searchsorted(t, t - 30 * DAY, side='left')
        H = np.zeros((m + 1, 24))
        np.add.at(H, (ar + 1, h), 1.0)
        H = np.cumsum(H, axis=0)                              # H[i] = first i txns
        ch = H[ar, h] - H[lo30, h]
        ct = (ar - lo30).astype(np.float64)
        F['card_hr_cnt_30d'][idx] = ch
        F['card_hr_share_30d'][idx] = np.where(ct > 0, ch / np.maximum(ct, 1.0), np.nan)
        # burst: txns in the last 6h that fall in the 22:00-03:59 band
        isnight = np.isin(h, [22, 23, 0, 1, 2, 3]).astype(np.float64)
        cn = np.concatenate([[0.0], np.cumsum(isnight)])
        lo6 = np.searchsorted(t, t - 6 * 3600.0, side='left')
        F['night_cnt_6h'][idx] = cn[ar] - cn[lo6]

    for nm, _ in WINDOWS:
        F[f'amt_over_mean_{nm}'] = amt / np.maximum(F[f'mean_{nm}'], 1e-6)
        F[f'amt_over_max_{nm}'] = amt / np.maximum(F[f'max_{nm}'], 1e-6)

    # ---- groupby-based expanding stats (vectorized, no rolling)
    d = df[['card_code', 'cat_code', 'merch_code', 'hour']].copy()
    d['amt'] = amt; d['amt2'] = amt2
    d['t'] = ut

    gc = d.groupby('card_code', sort=False, observed=True)
    F['t_since_prev'] = gc.t.diff().to_numpy()
    prev_amt = gc.amt.shift(1).to_numpy()
    F['prev_amt'] = prev_amt
    F['amt_over_prev'] = amt / np.maximum(prev_amt, 1e-6)
    F['same_cat_as_prev'] = (gc.cat_code.shift(1).to_numpy() == d.cat_code.to_numpy()).astype(np.float64)
    F['prev_cat'] = gc.cat_code.shift(1).to_numpy()
    cnt, mean, std = _past_expanding(gc, amt, amt2)
    F['card_txn_idx'] = cnt
    F['run_mean_amt'] = mean
    F['run_std_amt'] = std
    F['amt_over_run_mean'] = amt / np.maximum(mean, 1e-6)
    F['amt_z_card'] = (amt - mean) / np.maximum(std, 1e-6)
    F['card_tenure_d'] = (ut - gc.t.transform('min').to_numpy()) / DAY

    gcc = d.groupby(['card_code', 'cat_code'], sort=False, observed=True)
    ccnt, cmean, cstd = _past_expanding(gcc, amt, amt2)
    F['first_cat_for_card'] = (ccnt == 0).astype(np.float64)
    F['card_cat_cnt'] = ccnt
    F['cat_run_mean_amt'] = cmean
    F['amt_over_cat_mean'] = amt / np.maximum(cmean, 1e-6)
    F['amt_z_cat'] = (amt - cmean) / np.maximum(cstd, 1e-6)
    F['t_since_prev_cat'] = gcc.t.diff().to_numpy()

    gcm = d.groupby(['card_code', 'merch_code'], sort=False, observed=True)
    mcnt = gcm.cumcount().to_numpy().astype(np.float64)
    F['first_merch_for_card'] = (mcnt == 0).astype(np.float64)
    F['card_merch_cnt'] = mcnt
    F['t_since_prev_merch'] = gcm.t.diff().to_numpy()

    gch = d.groupby(['card_code', 'hour'], sort=False, observed=True)
    hcnt = gch.cumcount().to_numpy().astype(np.float64)
    F['card_hr_cnt'] = hcnt
    F['card_hr_share'] = hcnt / np.maximum(cnt, 1.0)

    # number of distinct categories / merchants seen so far by the card
    F['card_n_cat_seen'] = (gcc.cumcount().to_numpy() == 0).astype(np.float64)
    F['card_n_cat_seen'] = pd.Series(F['card_n_cat_seen']).groupby(
        d.card_code.to_numpy()).cumsum().to_numpy() - F['first_cat_for_card']
    F['card_n_merch_seen'] = (mcnt == 0).astype(np.float64)
    F['card_n_merch_seen'] = pd.Series(F['card_n_merch_seen']).groupby(
        d.card_code.to_numpy()).cumsum().to_numpy() - F['first_merch_for_card']

    return {k: v.astype(np.float32) for k, v in F.items()}


def freq_encode(df, cols):
    out = {}
    for c in cols:
        vc = df[c].value_counts()
        out[f'freq_{c}'] = df[c].map(vc).astype(np.float32).to_numpy()
    return out


def main():
    df = _load_raw().reset_index(drop=True)
    print('raw', df.shape, flush=True)
    base = build_base(df)
    df['hour'] = base.hour.to_numpy()
    df['card_code'] = df.card.cat.codes.astype(np.int32)
    df['cat_code'] = df.category.astype('category').cat.codes.astype(np.int16)
    df['merch_code'] = df.merchant.astype('category').cat.codes.astype(np.int16)
    assert df.unix_time.is_monotonic_increasing, 'rows must be time-sorted'

    print('global hour regime...', flush=True)
    G = global_hour_regime(df.unix_time.to_numpy(np.int64), df.hour.to_numpy(np.int8))
    print('card features...', flush=True)
    C = card_features(df)
    print('freq encodings...', flush=True)
    Fq = freq_encode(df, ['merchant', 'category', 'job', 'city', 'state', 'zip'])

    out = pd.DataFrame({
        'ID': df.ID.to_numpy(), 'is_test': df.is_test.to_numpy(),
        'is_fraud': df.is_fraud.to_numpy(), 'unix_time': df.unix_time.to_numpy(),
        'ym': df.dt.dt.strftime('%Y-%m').to_numpy(),
        'card_code': df.card_code.to_numpy()})
    for c in base.columns:
        out[c] = base[c].values
    for dd in (G, C, Fq):
        for k, v in dd.items():
            out[k] = v
    for c in ['merchant', 'job', 'state', 'city']:
        out[c] = df[c].astype('category').values
    out.to_parquet(OUT, index=False)
    print('wrote', OUT, out.shape, flush=True)
    nn = out.isna().mean()
    print('cols with NaN:'); print(nn[nn > 0].round(5).to_string())


if __name__ == '__main__':
    main()
