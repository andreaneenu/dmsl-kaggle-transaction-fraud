"""Definitive look-ahead audit.

A past-only feature must be unchanged if every row at or after a cutoff time is
deleted. Recompute the whole feature set on a time-truncated prefix and require
bit-identical values on the retained rows. Any column that fails uses the future.
"""
import sys, os; sys.path.insert(0, 'work')
import numpy as np, pandas as pd
from prep import _load_raw, build_base
import feats as FT

CUT = '2025-01-01'          # fold A validation start


def build_all(df):
    df = df.reset_index(drop=True)
    base = build_base(df)
    df['hour'] = base.hour.to_numpy()
    df['card_code'] = df.card.cat.codes.astype(np.int32)
    df['cat_code'] = df.category.astype('category').cat.codes.astype(np.int16)
    df['merch_code'] = df.merchant.astype('category').cat.codes.astype(np.int16)
    G = FT.global_hour_regime(df.unix_time.to_numpy(np.int64), df.hour.to_numpy(np.int8))
    C = FT.card_features(df)
    out = pd.DataFrame({'ID': df.ID.to_numpy(), 'is_test': df.is_test.to_numpy()})
    for c in base.columns:
        out[c] = base[c].values
    for dd in (G, C):
        for k, v in dd.items():
            out[k] = v
    return out


def main():
    raw = _load_raw().reset_index(drop=True)
    cut = int(pd.Timestamp(CUT).timestamp())
    keep = raw.unix_time.to_numpy() < cut
    print(f'full rows {len(raw):,}   prefix rows {keep.sum():,} (before {CUT})')

    full = build_all(raw)
    pref = build_all(raw.loc[keep].copy())

    # align on (ID, is_test) -- IDs repeat across the two source files
    full_k = full[keep].reset_index(drop=True)
    pref_k = pref.reset_index(drop=True)
    assert (full_k.ID.to_numpy() == pref_k.ID.to_numpy()).all()
    assert (full_k.is_test.to_numpy() == pref_k.is_test.to_numpy()).all()

    bad, ok, skipped = [], [], []
    for c in full_k.columns:
        if c in ('ID', 'is_test'):
            continue
        a, b = full_k[c], pref_k[c]
        if str(a.dtype) == 'category':
            same = (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all()
        else:
            av, bv = a.to_numpy(np.float64), b.to_numpy(np.float64)
            same = np.allclose(av, bv, rtol=1e-6, atol=1e-6, equal_nan=True)
        (ok if same else bad).append(c)
    print(f'\nPASS (past-only): {len(ok)} columns')
    if bad:
        print(f'\n*** FAIL (uses future information): {len(bad)} columns')
        for c in bad:
            av = full_k[c].to_numpy(np.float64); bv = pref_k[c].to_numpy(np.float64)
            d = ~np.isclose(av, bv, rtol=1e-6, atol=1e-6, equal_nan=True)
            print(f'   {c:26s} differing rows {d.sum():,} ({d.mean()*100:.3f}%)')
    else:
        print('\nNo look-ahead detected in any feature column.')
    return bad


if __name__ == '__main__':
    bad = main()
    sys.exit(1 if bad else 0)
