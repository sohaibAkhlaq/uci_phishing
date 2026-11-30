"""Hand-computed toy cases, cross-checked against scikit-learn."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import metrics as m

# TP: idx 0,1 | FN: idx 2 | FP: idx 3 | TN: idx 4,5,6,7
Y_TRUE = np.array([1, 1, 1, 0, 0, 0, 0, 0])
Y_PRED = np.array([1, 1, 0, 1, 0, 0, 0, 0])


def test_confusion():
    assert m.confusion(Y_TRUE, Y_PRED) == (2, 1, 4, 1)


def test_threshold_metrics():
    assert m.accuracy(Y_TRUE, Y_PRED) == pytest.approx(6 / 8)
    assert m.precision(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)
    assert m.recall(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)
    assert m.f1(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)


def test_zero_division():
    assert m.precision([1, 0], [0, 0]) == 0.0
    assert m.f1([1, 0], [0, 0]) == 0.0


def test_roc_auc_hand_computed():
    # pairs (pos, neg): 0.8>0.1, 0.8>0.4, 0.35>0.1, 0.35<0.4 -> 3/4
    assert m.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_roc_auc_ties():
    # pos {0.5, 0.9}, neg {0.5, 0.1}: 0.5 + 1 + 1 + 1 = 3.5 of 4
    assert m.roc_auc([1, 1, 0, 0], [0.5, 0.9, 0.5, 0.1]) == pytest.approx(0.875)


def test_roc_auc_matches_sklearn_with_many_ties():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 500)
    s = rng.integers(0, 10, 500) / 10
    assert m.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_report_dict_threshold():
    r = m.report_dict([1, 0, 1, 0], [0.5, 0.49, 0.2, 0.7], threshold=0.5)
    assert r["confusion"] == {"TP": 1, "FP": 1, "TN": 1, "FN": 1}
    assert r["accuracy"] == 0.5
