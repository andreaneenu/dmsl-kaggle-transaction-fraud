"""Compromise-window segmentation.

Measured on the 1,087 compromised cards in fraudTrain.csv, with zero exceptions:

  * no legitimate transaction ever falls between a card's first and last fraud
    (10,593 transactions inside the windows, 10,593 of them fraud)
  * the frauds are contiguous in the card's transaction SEQUENCE, not merely
    close in time (1,087 / 1,087 cards)
  * the window spans 1.90-1.97 days for the middle 50% of cards
  * it holds ~10 transactions (range 2-19)

So fraud detection here is segmentation, not classification: for each card pick
ONE contiguous run of its transactions. The number of flagged rows then falls out
of the structure instead of being a threshold tuned on a leaderboard.

Scoring a candidate window W, against the null "this card has no window":

    score(W) = sum_{t in W} logLR(t)  +  log P(len(W))  +  log P(span(W))  +  bias

where logLR(t) = logit(p_t) - logit(pi) converts the model's posterior back to a
likelihood ratio (pi = prevalence the model was fitted at). All priors are
estimated on the fold's TRAINING labels only.
"""
import numpy as np

MAX_LEN = 26          # train max is 19; leave headroom
MAX_SPAN = 3.2 * 86400
DAY = 86400.0


def fit_priors(times, is_fraud, card_codes, n_len=MAX_LEN + 1, span_bins=40,
               smooth=1.0):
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
                len_mean=float(lens.mean()), span_mean=float(spans.mean() / DAY))


def _span_logp(span, pri):
    b = np.clip(np.searchsorted(pri['span_edges'], span, 'right') - 1,
                0, len(pri['log_span']) - 1)
    out = pri['log_span'][b]
    return np.where(span > MAX_SPAN, -1e9, out)


def best_window_per_card(times, loglr, card_codes, pri, bias=0.0):
    """For each card return (start_idx, end_idx, score) of its best window.

    Vectorised over window START for each candidate LENGTH, so the cost is
    MAX_LEN numpy passes per card rather than an O(n^2) python scan.
    Indices are positions within the card's own time-sorted block.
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
            k = int(np.argmax(sc))
            if sc[k] > best[0]:
                best = (float(sc[k]), int(i[k]), int(i[k] + L))
        res[card] = (best[1], best[2], best[0])
    return res, order, inv, uniq, starts, ends


def segment(times, loglr, card_codes, pri, bias=0.0, min_score=0.0):
    """Return a 0/1 prediction per row (original row order)."""
    res, order, inv, uniq, starts, ends = best_window_per_card(
        times, loglr, card_codes, pri, bias)
    pred_sorted = np.zeros(len(times), dtype=np.int8)
    for card, a, b in zip(uniq, starts, ends):
        i, j, sc = res[card]
        if sc > min_score:
            pred_sorted[a + i:a + j] = 1
    return pred_sorted[inv], res


def window_scores(times, loglr, card_codes, pri, bias=0.0):
    """Per-card best-window score, for sweeping the accept threshold cheaply."""
    res, order, inv, uniq, starts, ends = best_window_per_card(
        times, loglr, card_codes, pri, bias)
    return res, order, inv, uniq, starts, ends


def apply_threshold(res, order, inv, uniq, starts, ends, n, min_score):
    pred_sorted = np.zeros(n, dtype=np.int8)
    for card, a, b in zip(uniq, starts, ends):
        i, j, sc = res[card]
        if sc > min_score:
            pred_sorted[a + i:a + j] = 1
    return pred_sorted[inv]
