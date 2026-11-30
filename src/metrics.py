"""Binary classification metrics written with NumPy only. Positive class = 1 (phishing)."""
import numpy as np


def _as_int(a):
    return np.asarray(a).ravel().astype(int)


def _ratio(num, den):
    """num / den, defined as 0.0 when den is zero."""
    return float(num / den) if den else 0.0


def confusion(y_true, y_pred):
    """Return (TP, FP, TN, FN)."""
    t, p = _as_int(y_true), _as_int(y_pred)
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same length")
    return (int(((t == 1) & (p == 1)).sum()), int(((t == 0) & (p == 1)).sum()),
            int(((t == 0) & (p == 0)).sum()), int(((t == 1) & (p == 0)).sum()))


def accuracy(y_true, y_pred):
    tp, fp, tn, fn = confusion(y_true, y_pred)
    return _ratio(tp + tn, tp + fp + tn + fn)


def precision(y_true, y_pred):
    tp, fp, _, _ = confusion(y_true, y_pred)
    return _ratio(tp, tp + fp)


def recall(y_true, y_pred):
    tp, _, _, fn = confusion(y_true, y_pred)
    return _ratio(tp, tp + fn)


def fbeta(y_true, y_pred, beta=1.0):
    tp, fp, _, fn = confusion(y_true, y_pred)
    b2 = beta ** 2
    return _ratio((1 + b2) * tp, (1 + b2) * tp + b2 * fn + fp)


def f1(y_true, y_pred):
    return fbeta(y_true, y_pred, 1.0)


def _average_ranks(x):
    """1-based ranks where tied values share the mean of their positions."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2.0)[inverse]


def roc_auc(y_true, y_score):
    """Mann-Whitney U form: P(score_pos > score_neg) + 0.5 * P(tie)."""
    t = _as_int(y_true)
    s = np.asarray(y_score, dtype=float).ravel()
    n_pos = int((t == 1).sum())
    n_neg = len(t) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both classes")
    rank_sum = _average_ranks(s)[t == 1].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def report_dict(y_true, y_score, threshold=0.5):
    """All metrics for scores in [0, 1]; predict 1 when score >= threshold."""
    y_pred = (np.asarray(y_score, dtype=float).ravel() >= threshold).astype(int)
    tp, fp, tn, fn = confusion(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1(y_true, y_pred),
        "f2": fbeta(y_true, y_pred, 2.0),
        "roc_auc": roc_auc(y_true, y_score),
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }
