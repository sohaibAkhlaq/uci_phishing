"""PyTorch MLP with an explicit training loop, early stopping and checkpointing.

Library docs used: torch.nn, torch.optim.Adam, torch.nn.BCEWithLogitsLoss,
torch.utils.data.DataLoader, torch.save / torch.load.
This module only ever receives training and validation data for fitting.
"""
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import metrics
from src.utils import SEED

ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
BATCH_SIZE, PATIENCE, MAX_EPOCHS = 64, 10, 200


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)  # same reduction order on every run
    torch.use_deterministic_algorithms(True)


class PhishMLP(nn.Module):
    """[Linear -> activation -> dropout] per hidden size, then one output logit."""

    def __init__(self, n_features=30, hidden=(32, 16), activation="relu", dropout=0.0):
        super().__init__()
        layers, width = [], n_features
        for size in hidden:
            layers += [nn.Linear(width, size), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, 1))  # no sigmoid: BCEWithLogitsLoss expects logits
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def _tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def evaluate(model, X, y, loss_fn=None):
    """Return (loss, accuracy) in eval mode without gradients."""
    loss_fn = loss_fn or nn.BCEWithLogitsLoss()
    model.eval()
    with torch.no_grad():
        logits = model(_tensor(X))
        target = _tensor(y)
        loss = loss_fn(logits, target).item()
        accuracy = ((logits >= 0).float() == target).float().mean().item()
    return loss, accuracy


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(_tensor(X))).numpy().astype(float)


def load_checkpoint(path):
    """Rebuild the model stored at path. Returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = PhishMLP(ckpt["n_features"], cfg["hidden"], cfg["activation"], cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def train_model(config, X_train, y_train, X_val, y_val, seed=SEED, checkpoint_path=None,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE):
    """Train with Adam and early stopping on validation loss.

    config: {"hidden": [...], "activation": str, "dropout": float, "lr": float}.
    The best weights are saved to checkpoint_path whenever validation loss
    improves and restored from that file afterwards (kept in memory when no
    path is given). Returns (model_at_best_epoch, result dict).
    """
    seed_everything(seed)
    n_features = np.asarray(X_train).shape[1]
    model = PhishMLP(n_features, config["hidden"], config["activation"], config["dropout"])
    loader = DataLoader(TensorDataset(_tensor(X_train), _tensor(y_train)),
                        batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best_loss, best_epoch, best_state, waited = float("inf"), 0, None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Both splits are measured after the epoch, in eval mode, so they compare.
        train_loss, train_acc = evaluate(model, X_train, y_train, loss_fn)
        val_loss, val_acc = evaluate(model, X_val, y_val, loss_fn)
        for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc)):
            history[key].append(value)

        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            if checkpoint_path is None:
                best_state = copy.deepcopy(model.state_dict())
            else:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                            "val_loss": val_loss, "config": dict(config),
                            "n_features": int(n_features), "seed": seed}, checkpoint_path)
        else:
            waited += 1
            if waited >= patience:
                break

    if best_epoch == 0:
        raise RuntimeError("validation loss was never finite")
    if checkpoint_path is None:
        model.load_state_dict(best_state)
        model.eval()
    else:
        model, _ = load_checkpoint(checkpoint_path)

    probs = predict_proba(model, X_val)
    result = {"config": dict(config), "seed": seed, "batch_size": batch_size,
              "patience": patience, "max_epochs": max_epochs, "optimizer": "Adam",
              "n_parameters": count_parameters(model), "epochs_run": len(history["val_loss"]),
              "best_epoch": best_epoch, "best_val_loss": best_loss,
              "val_metrics": metrics.report_dict(y_val, probs), "history": history}
    return model, result
