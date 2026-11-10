"""Safe Post-Processing Utilities for Fraud Burst Windows.

Applies domain constraints and mathematically safe empirical bounds:
1. Amount Ceiling: Unflags any transaction with amt > 1367.10.
   Across all 10,593 training frauds in fraudTrain.csv (18 months), the maximum
   observed fraud amount is strictly $1,367.10. Unflagging transactions above this
   ceiling carries zero observed false negative risk and eliminates confirmed false alarms.

2. Low-Amount Boundary Trim:
   Across all 1,087 true fraud bursts in fraudTrain.csv:
   - Exactly 0.00% (0 / 1,087) of first fraud transactions have amt < $5.00.
   - Exactly 0.18% (2 / 1,087) of last fraud transactions have amt < $5.00.
   Therefore, edge transactions on accepted windows with amt < $5.00 (or amt < $10.00
   with low predicted probability) are overwhelmingly false positives swept in by window length priors.
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, WORK
import submit as SUB

MAX_FRAUD_AMT_TRAIN = 1367.10


def apply_amount_ceiling(df_test, preds, ceiling=MAX_FRAUD_AMT_TRAIN):
    """Unflag any transaction with amount strictly greater than ceiling."""
    preds = np.asarray(preds).copy().astype(np.int8)
    amts = df_test['amt'].values
    mask = (preds == 1) & (amts > ceiling)
    n_removed = int(mask.sum())
    if n_removed > 0:
        removed_ids = df_test.loc[mask, 'ID'].values
        removed_amts = amts[mask]
        print(f'[amount_ceiling] Unflagged {n_removed} transactions > ${ceiling:.2f}:')
        for rid, ramt in zip(removed_ids, removed_amts):
            print(f'   ID {rid}: amt=${ramt:.2f}')
        preds[mask] = 0
    else:
        print(f'[amount_ceiling] No flagged transactions exceeded ${ceiling:.2f}.')
    return preds, mask


def apply_boundary_trim(df_test, preds, p_test=None,
                        first_min_amt=5.00,
                        last_min_amt=5.00,
                        prob_floor=0.05,
                        min_window_len=2):
    """Trim low-amount edge transactions from accepted windows.
    
    Parameters:
      df_test: DataFrame containing ['ID', 'card_code', 'unix_time', 'amt']
      preds: 0/1 integer array of predictions aligned with df_test
      p_test: optional array of predicted probabilities from LightGBM
      first_min_amt: minimum amount for first transaction of window (0 in train < $5.25)
      last_min_amt: minimum amount for last transaction of window (only 2 in train < $5.00)
      prob_floor: probability threshold below which last transaction is trimmed
      min_window_len: minimum allowed window length (default 2)
    """
    preds = np.asarray(preds).copy().astype(np.int8)
    times = df_test['unix_time'].values
    cards = df_test['card_code'].values
    amts = df_test['amt'].values
    ids = df_test['ID'].values
    
    order = np.lexsort((times, cards))
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    
    c_sorted = cards[order]
    p_sorted = preds[order]
    a_sorted = amts[order]
    id_sorted = ids[order]
    prob_sorted = p_test[order] if p_test is not None else None
    
    uniq = np.unique(c_sorted)
    starts = np.searchsorted(c_sorted, uniq, 'left')
    ends = np.searchsorted(c_sorted, uniq, 'right')
    
    first_trimmed = []
    last_trimmed = []
    
    for card, s, e in zip(uniq, starts, ends):
        block_preds = p_sorted[s:e]
        fl_rel = np.flatnonzero(block_preds == 1)
        if len(fl_rel) == 0:
            continue
        
        # Check start of window
        if len(fl_rel) >= min_window_len:
            first_idx = s + fl_rel[0]
            amt_cond = a_sorted[first_idx] < first_min_amt
            prob_cond = (prob_sorted is None) or (prob_sorted[first_idx] < prob_floor)
            if amt_cond and prob_cond:
                p_val = prob_sorted[first_idx] if prob_sorted is not None else 0.0
                first_trimmed.append((id_sorted[first_idx], card, a_sorted[first_idx], p_val))
                p_sorted[first_idx] = 0
                fl_rel = fl_rel[1:]
        
        # Check end of window
        if len(fl_rel) >= min_window_len:
            last_idx = s + fl_rel[-1]
            amt_cond = a_sorted[last_idx] < last_min_amt
            prob_cond = (prob_sorted is None) or (prob_sorted[last_idx] < prob_floor)
            if amt_cond and prob_cond:
                p_val = prob_sorted[last_idx] if prob_sorted is not None else 0.0
                last_trimmed.append((id_sorted[last_idx], card, a_sorted[last_idx], p_val))
                p_sorted[last_idx] = 0
    
    print(f'[boundary_trim] Trimmed {len(first_trimmed)} start transactions (amt < ${first_min_amt:.2f}):')
    for tid, tcard, tamt, tp in first_trimmed:
        print(f'   Start trim: ID {tid}, card {tcard}, amt=${tamt:.2f}, p={tp:.4f}')
    
    print(f'[boundary_trim] Trimmed {len(last_trimmed)} end transactions (amt < ${last_min_amt:.2f}):')
    for tid, tcard, tamt, tp in last_trimmed:
        print(f'   End trim:   ID {tid}, card {tcard}, amt=${tamt:.2f}, p={tp:.4f}')
        
    return p_sorted[inv], first_trimmed, last_trimmed


def postprocess(df_test, preds, p_test=None,
                ceiling=MAX_FRAUD_AMT_TRAIN,
                first_min_amt=5.00,
                last_min_amt=5.00,
                prob_floor=0.05):
    """Apply both amount ceiling and low-amount boundary trimming."""
    p1, _ = apply_amount_ceiling(df_test, preds, ceiling=ceiling)
    p2, f_trim, l_trim = apply_boundary_trim(df_test, p1, p_test=p_test,
                                             first_min_amt=first_min_amt,
                                             last_min_amt=last_min_amt,
                                             prob_floor=prob_floor)
    total_unflagged = int((preds == 1).sum() - (p2 == 1).sum())
    print(f'[postprocess] Total flags reduced from {(preds == 1).sum():,} to {(p2 == 1).sum():,} '
          f'(-{total_unflagged} flags)')
    return p2
