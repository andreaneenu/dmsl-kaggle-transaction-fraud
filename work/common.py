"""Shared utilities: metric, folds, experiment logging."""
import numpy as np, pandas as pd, os, json, time

# All paths resolve from this file's location so the pipeline runs from any cwd.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'work')


def _find_data():
    """Locate the folder holding fraudTrain.csv / fraudTest.csv."""
    for cand in ('data', 'transaction-fraud-detection', '.'):
        d = os.path.join(ROOT, cand)
        if os.path.exists(os.path.join(d, 'fraudTrain.csv')):
            return d + os.sep
    raise FileNotFoundError(
        'Could not find fraudTrain.csv / fraudTest.csv. '
        f'Put both files in: {os.path.join(ROOT, "data")}')


D = _find_data() if os.environ.get('FRAUD_SKIP_DATA_CHECK') != '1' else 'data/'
TP_V, FN_V, FP_V = 50.0, -100.0, -5.0
SEED = 42

def utility(y_true, y_pred):
    y_true = np.asarray(y_true).astype(np.int8); y_pred = np.asarray(y_pred).astype(np.int8)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return TP_V*tp + FN_V*fn + FP_V*fp

def sweep_threshold(y_true, p, grid=None):
    """Return (best_thr, best_util, DataFrame of thr/util/tp/fn/fp/posrate).
    Exact: utility is piecewise-constant in thr, evaluated on a dense grid."""
    y_true = np.asarray(y_true).astype(np.int8); p = np.asarray(p, dtype=np.float64)
    if grid is None:
        grid = np.unique(np.concatenate([
            np.linspace(0.0005, 0.05, 200), np.linspace(0.05, 0.3, 100),
            np.linspace(0.3, 0.9, 40)]))
    order = np.argsort(-p)
    ps, ys = p[order], y_true[order]
    cum_tp = np.cumsum(ys)                       # TP if we flag top-k
    cum_fp = np.cumsum(1 - ys)
    n_pos = int(ys.sum())
    # k = number flagged at threshold t  == count(p >= t)
    ks = np.searchsorted(-ps, -grid, side='right')
    tp = np.where(ks > 0, cum_tp[np.clip(ks-1, 0, None)], 0)
    fp = np.where(ks > 0, cum_fp[np.clip(ks-1, 0, None)], 0)
    fn = n_pos - tp
    util = TP_V*tp + FN_V*fn + FP_V*fp
    df = pd.DataFrame({'thr': grid, 'util': util, 'tp': tp, 'fn': fn, 'fp': fp,
                       'posrate': ks/len(ps)})
    i = int(np.argmax(util))
    return float(grid[i]), float(util[i]), df

def util_context(y_true, util):
    y_true = np.asarray(y_true); n_pos = int(y_true.sum())
    return {'n_pos': n_pos, 'max_possible': TP_V*n_pos, 'allzero': FN_V*n_pos,
            'frac_of_max': util/(TP_V*n_pos) if n_pos else np.nan,
            'util_per_fraud': util/n_pos if n_pos else np.nan}

# ---- time-based folds (month periods, inclusive) ----
FOLDS = {
    'A': {'train': ('2024-01', '2024-12'), 'valid': ('2025-01', '2025-06')},
    'B': {'train': ('2024-01', '2024-06'), 'valid': ('2024-07', '2024-12')},
}

def month_mask(months, lo, hi):
    return (months >= lo) & (months <= hi)

def log_experiment(row, path=None):
    path = path or os.path.join(ROOT, 'experiments.csv')
    row = dict(row); row.setdefault('ts', time.strftime('%Y-%m-%d %H:%M:%S'))
    df = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode='a', header=header, index=False)
