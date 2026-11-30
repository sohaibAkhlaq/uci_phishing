"""The single-use guard, exercised on synthetic data in a temporary directory."""
import numpy as np
import pytest

from src.final import choose_threshold, run_final

CONFIG = {"hidden": [8], "activation": "relu", "dropout": 0.0, "lr": 0.01}


def _data():
    rng = np.random.default_rng(42)
    out = {}
    for name, n in (("train", 200), ("val", 60), ("test", 60)):
        X = rng.normal(size=(n, 4))
        out[f"X_{name}"], out[f"y_{name}"] = X, (X[:, 0] > 0).astype(int)
    out["splits"] = {"test": np.arange(60)}
    return out


def test_choose_threshold_prefers_recall():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    threshold, _ = choose_threshold(y, p)
    assert 0.2 < threshold < 0.3  # catches all positives at one false positive


def test_test_split_is_evaluated_only_once(tmp_path):
    dirs = {"results_dir": tmp_path, "models_dir": tmp_path, "figures_dir": tmp_path}
    data = _data()
    first = run_final(data, CONFIG, **dirs)
    stamp = (tmp_path / "test_metrics.json").stat().st_mtime_ns
    # a second call must not look at the test arrays at all
    data.pop("X_test"), data.pop("y_test")
    assert run_final(data, CONFIG, **dirs) == first
    assert (tmp_path / "test_metrics.json").stat().st_mtime_ns == stamp
    assert len((tmp_path / "test_eval_log.txt").read_text().splitlines()) == 1

    with pytest.raises(RuntimeError):
        run_final(data, {**CONFIG, "lr": 0.001}, **dirs)
    (tmp_path / "test_metrics.json").unlink()
    with pytest.raises(RuntimeError):
        run_final(data, CONFIG, **dirs)
