"""Submission construction, validation and sanity reporting."""
import numpy as np, pandas as pd, os, sys
sys.path.insert(0, os.path.dirname(__file__))

N_TEST = 469843          # verified from fraudTest.csv: IDs 0..469842 inclusive


def validate(path, test_ids=None):
    """Hard gate. Raises on anything the grader would reject."""
    sub = pd.read_csv(path)
    errs = []
    if list(sub.columns) != ['ID', 'is_fraud']:
        errs.append(f'columns are {list(sub.columns)}, expected [ID, is_fraud]')
    if len(sub) != N_TEST:
        errs.append(f'{len(sub)} rows, expected {N_TEST}')
    if sub.isna().any().any():
        errs.append(f'NaNs present: {sub.isna().sum().to_dict()}')
    if not np.issubdtype(sub.is_fraud.dtype, np.integer):
        errs.append(f'is_fraud dtype is {sub.is_fraud.dtype}, expected integer')
    bad = set(np.unique(sub.is_fraud)) - {0, 1}
    if bad:
        errs.append(f'is_fraud has values outside {{0,1}}: {sorted(bad)}')
    if sub.ID.duplicated().any():
        errs.append(f'{int(sub.ID.duplicated().sum())} duplicate IDs')
    if test_ids is not None:
        if set(sub.ID) != set(test_ids):
            errs.append('ID set does not match the test file')
        if not (sub.ID.to_numpy() == np.asarray(test_ids)).all():
            errs.append('ID order differs from the test file (set matches)')
    if errs:
        raise ValueError('submission invalid:\n  - ' + '\n  - '.join(errs))
    pr = sub.is_fraud.mean()
    print(f'[validate] OK  {path}  rows={len(sub)}  positives={int(sub.is_fraud.sum()):,}'
          f'  posrate={pr:.5f}')
    return sub


def build(test_ids, proba, thr, path, unix_time=None, val_posrate=None):
    pred = (np.asarray(proba) >= thr).astype(np.int8)
    sub = pd.DataFrame({'ID': np.asarray(test_ids).astype(np.int64),
                        'is_fraud': pred.astype(np.int64)})
    sub = sub.sort_values('ID').reset_index(drop=True)
    sub.to_csv(path, index=False)
    s = validate(path, test_ids=np.sort(np.asarray(test_ids)))
    pr = s.is_fraud.mean()
    print(f'[build] thr={thr:.5f}  test posrate={pr:.5f}', end='')
    if val_posrate is not None:
        print(f'  (validation posrate at same thr={val_posrate:.5f}, '
              f'ratio={pr/max(val_posrate,1e-12):.3f})')
    else:
        print()
    if unix_time is not None:
        ym = pd.to_datetime(np.asarray(unix_time), unit='s').strftime('%Y-%m')
        g = pd.DataFrame({'ym': ym, 'p': pred}).groupby('ym').p.agg(['size', 'sum', 'mean'])
        g.columns = ['n', 'n_flagged', 'flag_rate']
        print('[build] predicted positive rate by test month:')
        print(g.to_string())
    return sub


def plot_util_vs_thr(curves, path='utility_vs_threshold.png', chosen=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(curves), figsize=(6 * len(curves), 4.2), squeeze=False)
    for ax, (name, c) in zip(axes[0], curves.items()):
        npos = c.attrs.get('n_pos', None)
        y = c.util / npos if npos else c.util
        ax.plot(c.thr, y, lw=1.6, color='#2563eb')
        i = int(np.argmax(c.util.to_numpy()))
        ax.axvline(c.thr.iloc[i], color='#16a34a', ls='--', lw=1,
                   label=f'fold best {c.thr.iloc[i]:.4f}')
        if chosen is not None:
            ax.axvline(chosen, color='#dc2626', ls='-', lw=1.2, label=f'chosen {chosen:.4f}')
        ax.axvline(5 / 155, color='#a855f7', ls=':', lw=1.2, label='5/155 = 0.0323')
        ax.set_xscale('log'); ax.set_xlabel('threshold')
        ax.set_ylabel('utility per fraud' if npos else 'utility')
        ax.set_title(name); ax.grid(alpha=.3); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=130)
    print('wrote', path)
    return path
