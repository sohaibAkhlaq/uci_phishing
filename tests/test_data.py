import joblib
import numpy as np
import pytest

from src.data import TARGET, deduplicate, load_raw, prepare, recode
from src.utils import MODELS_DIR


@pytest.fixture(scope="module")
def data():
    return prepare(save=True)


def test_recode_mapping():
    raw = load_raw()
    out = recode(raw)
    assert ((out[TARGET] == 1) == (raw["Result"] == -1)).all()
    assert set(out[TARGET].unique()) == {0, 1}


def test_dedup_removes_all_duplicates(data):
    assert not data["df"].duplicated().any()
    assert len(data["df"]) == len(deduplicate(recode(load_raw())))
    s = data["summary"]
    assert s["rows"] - s["exact_duplicate_rows"] == s["rows_after_dedup"]


def test_splits_disjoint_and_complete(data):
    tr, va, te = (set(data["splits"][k].tolist()) for k in ("train", "val", "test"))
    assert not tr & va and not tr & te and not va & te
    assert len(tr | va | te) == len(data["df"])


def test_split_sizes(data):
    n = len(data["df"])
    for name, frac in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(len(data["splits"][name]) / n - frac) < 0.005


def test_class_ratio_within_one_point(data):
    full = data["y_all"].mean()
    for name in ("train", "val", "test"):
        assert abs(data[f"y_{name}"].mean() - full) < 0.01


def test_scaler_fit_on_train_only(data):
    assert np.allclose(data["X_train"].mean(axis=0), 0, atol=1e-10)
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    assert np.allclose(scaler.mean_, data["X_train_raw"].mean(axis=0))
    assert scaler.n_samples_seen_ == len(data["y_train"])
