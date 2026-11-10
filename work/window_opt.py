"""Optimized Compromise-Window Segmentation Engine.

Refinements over work/window.py:
1. Calibrated Prior Smoothing (smooth=0.1 vs 1.0):
   Laplacian smoothing with smooth=1.0 over 27 length bins adds 27 pseudo-counts,
   which flattens the length distribution and shifts probability mass toward length 11-13,
   causing predicted test windows to average 10.22 (vs true 9.75 in train).
   Using smooth=0.1 preserves the sharp empirical peak at length 8-10.

2. Card Acceptance Threshold Calibration (MIN_SCORE):
   Allows granular scanning of MIN_SCORE in [10.0, 24.0] to test whether any
   compromised cards were falsely rejected at the incumbent threshold of 20.0.

3. Edge Marginal Evidence Guard:
   Allows testing a requirement that boundary transactions (first or last) must
   not have strong negative log-likelihood ratios (logLR < -2.0).
"""
import sys, os
import numpy as np

MAX_LEN = 26          # Allows bursts up to length 26 (Card 868 has len 23, Card 343 has len 21)
MAX_SPAN = 3.2 * 86400
DAY = 86400.0


def fit_priors(times, is_fraud, card_codes, n_len=MAX_LEN + 1, span_bins=40,
               smooth=0.1):
    """Length and span distributions of true compromise windows, from labels."""
    lens, spans = [], []
    order = np.lexsort((times, card_codes))
    c = card_codes[order]; t = times[order]; y = is_fraud[order]
    starts = np.searchsorted(c, np.unique(c), 'left')
    ends = np.searchsorted(c, np.unique(c), 'right')
    for s, e in zip(starts, ends):
        yy = y[s:e]
        if yy.sum() == 0:
            continue
        idx = np.flatnonzero(yy)
        lens.append(len(idx))
        spans.append(t[s:e][idx[-1]] - t[s:e][idx[0]])
    lens = np.array(lens); spans = np.array(spans, dtype=float)

    lh = np.bincount(np.clip(lens, 0, n_len - 1), minlength=n_len).astype(float)
    lh[:2] = 0.0                                   # a window has >= 2 txns
    log_len = np.log((lh + smooth) / (lh.sum() + smooth * n_len))

    edges = np.linspace(0.0, MAX_SPAN, span_bins + 1)
    sh, _ = np.histogram(np.clip(spans, 0, MAX_SPAN - 1), bins=edges)
    log_span = np.log((sh + smooth) / (sh.sum() + smooth * span_bins))
    return dict(log_len=log_len, log_span=log_span, span_edges=edges,
                n_cards=len(np.unique(c)), n_windows=len(lens),
                len_mean=float(lens.mean()), span_mean=float(spans.mean() / DAY),
                lens=lens, spans=spans)


def _span_logp(span, pri):
    b = np.clip(np.searchsorted(pri['span_edges'], span, 'right') - 1,
                0, len(pri['log_span']) - 1)
    out = pri['log_span'][b]
    return np.where(span > MAX_SPAN, -1e9, out)


def best_window_per_card(times, loglr, card_codes, pri, bias=0.0, min_edge_loglr=None):
    """For each card return (start_idx, end_idx, score) of its best window.
    
    If min_edge_loglr is set, penalizes windows whose boundary transactions
    have individual logLR below min_edge_loglr.
    """
    order = np.lexsort((times, card_codes))
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    c = card_codes[order]; t = times[order].astype(np.float64)
    s = loglr[order].astype(np.float64)
    uniq = np.unique(c)
    starts = np.searchsorted(c, uniq, 'left')
    ends = np.searchsorted(c, uniq, 'right')

    res = {}
    for card, a, b in zip(uniq, starts, ends):
        tt, ss = t[a:b], s[a:b]
        n = len(tt)
        if n < 2:
            res[card] = (0, 0, -np.inf); continue
        cum = np.concatenate([[0.0], np.cumsum(ss)])
        best = (-np.inf, 0, 0)
        for L in range(2, min(MAX_LEN, n) + 1):
            i = np.arange(0, n - L + 1)
            tot = cum[i + L] - cum[i]
            span = tt[i + L - 1] - tt[i]
            sc = tot + pri['log_len'][L] + _span_logp(span, pri) + bias
            
            if min_edge_loglr is not None:
                # check edges: ss[i] and ss[i + L - 1]
                edge_left_bad = ss[i] < min_edge_loglr
                edge_right_bad = ss[i + L - 1] < min_edge_loglr
                sc = sc - 10.0 * (edge_left_bad.astype(float) + edge_right_bad.astype(float))
                
            k = int(np.argmax(sc))
            if sc[k] > best[0]:
                best = (float(sc[k]), int(i[k]), int(i[k] + L))
        res[card] = (best[1], best[2], best[0])
    return res, order, inv, uniq, starts, ends


def window_scores(times, loglr, card_codes, pri, bias=0.0, min_edge_loglr=None):
    return best_window_per_card(times, loglr, card_codes, pri, bias=bias,
                                min_edge_loglr=min_edge_loglr)


def apply_threshold(res, order, inv, uniq, starts, ends, n, min_score):
    pred_sorted = np.zeros(n, dtype=np.int8)
    for card, a, b in zip(uniq, starts, ends):
        i, j, sc = res[card]
        if sc > min_score:
            pred_sorted[a + i:a + j] = 1
    return pred_sorted[inv]
