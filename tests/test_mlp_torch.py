import numpy as np
import torch
from torch import nn

from src.mlp_torch import PhishMLP, load_checkpoint, predict_proba, train_model

CONFIG = {"hidden": [8], "activation": "relu", "dropout": 0.2, "lr": 0.01}


def _toy(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


def test_output_is_a_single_logit_without_sigmoid():
    model = PhishMLP(5, [8, 4], "tanh", 0.0)
    assert model(torch.zeros(3, 5)).shape == (3,)
    assert isinstance(model.net[-1], nn.Linear)


def test_one_epoch_smoke_run_and_checkpoint(tmp_path):
    X, y = _toy(200, 0)
    Xv, yv = _toy(60, 1)
    path = tmp_path / "best.pt"
    model, result = train_model(CONFIG, X, y, Xv, yv, checkpoint_path=path, max_epochs=1)
    assert result["epochs_run"] == 1 and result["best_epoch"] == 1
    restored, ckpt = load_checkpoint(path)
    assert ckpt["epoch"] == 1 and ckpt["val_loss"] == result["best_val_loss"]
    assert np.allclose(predict_proba(model, Xv), predict_proba(restored, Xv))


def test_early_stopping_restores_best_epoch(tmp_path):
    X, y = _toy(40, 0)
    Xv, yv = _toy(40, 1)
    yv = 1 - yv  # validation loss must get worse as training succeeds
    model, result = train_model({**CONFIG, "dropout": 0.0}, X, y, Xv, yv,
                                checkpoint_path=tmp_path / "b.pt", patience=3, max_epochs=50)
    best = int(np.argmin(result["history"]["val_loss"])) + 1
    assert result["best_epoch"] == best
    assert result["epochs_run"] == best + 3


def test_same_seed_same_result():
    X, y = _toy(100, 0)
    a = train_model(CONFIG, X, y, X, y, max_epochs=3)[1]["history"]
    b = train_model(CONFIG, X, y, X, y, max_epochs=3)[1]["history"]
    assert a == b
