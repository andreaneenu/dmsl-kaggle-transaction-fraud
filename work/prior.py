"""Regime-invariant hour prior.

Fraud's hour-of-day profile is fixed across the whole timeline (~9% of frauds in
each of hours 0-3, ~25% in each of 22-23, ~0.8% in each of 4-21, in EVERY one of
the 18 training months). Legitimate traffic instead occupies a ~12h block that
rotates. So the expected fraud RATE among the transactions at a given
(day, hour) cell is

    p_hat(day, hour) = f[hour] * frauds_per_day / traffic(day, hour)

f[] and frauds_per_day come from the fold's TRAINING labels only; traffic() is a
count of unlabeled rows. The result transfers across regimes by construction: it
does not care which hours are currently busy, only how busy they are relative to
fraud's fixed appetite for that hour.
"""
import numpy as np, pandas as pd

ALPHA = 50.0        # Dirichlet smoothing on the hour profile


def hour_prior(ym, hour, unix_time, is_fraud, train_mask, alpha=ALPHA):
    """Returns dict of feature arrays for ALL rows, fitted only on train_mask."""
    hour = np.asarray(hour).astype(np.int64)
    day = (np.asarray(unix_time).astype(np.int64) // 86400)
    d = day - day.min()
    nd = int(d.max()) + 1

    # --- fraud hour profile f[h], from training labels only (smoothed)
    yf = np.asarray(is_fraud)
    tm = np.asarray(train_mask)
    fr = np.bincount(hour[tm & (yf == 1)], minlength=24).astype(np.float64)
    f_h = (fr + alpha) / (fr.sum() + 24 * alpha)

    # --- frauds per day, from training labels only
    n_train_days = len(np.unique(d[tm]))
    frauds_per_day = fr.sum() / max(n_train_days, 1)

    # --- unlabeled traffic per (day, hour) and its concurrent 3-day version
    T = np.zeros((nd, 24), dtype=np.float64)
    np.add.at(T, (d, hour), 1.0)
    C = np.vstack([np.zeros((1, 24)), np.cumsum(T, axis=0)])

    out = {}
    for W, tag in [(0, 'cur'), (1, '3d'), (7, '15d')]:
        lo = np.clip(d - W, 0, nd - 1)
        hi = np.clip(d + W, 0, nd - 1)
        traffic = C[hi + 1, hour] - C[lo, hour]
        span = (hi - lo + 1).astype(np.float64)
        exp_fraud = f_h[hour] * frauds_per_day * span
        p = exp_fraud / np.maximum(traffic, 1.0)
        out[f'hprior_{tag}'] = np.clip(p, 1e-7, 1.0).astype(np.float32)
        out[f'hprior_l{tag}'] = np.log(np.clip(p, 1e-7, 1e3)).astype(np.float32)
    out['hour_fraud_frac'] = f_h[hour].astype(np.float32)   # target-encoded hour
    return out


PRIOR_FEATS = ['hprior_cur', 'hprior_lcur', 'hprior_3d', 'hprior_l3d',
               'hprior_15d', 'hprior_l15d', 'hour_fraud_frac']
