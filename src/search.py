"""Hyperparameter grid on validation data only (results/grid.csv, best_config.json).

Nothing in this module reads the test split.
"""
import itertools

import numpy as np
import pandas as pd

from src.mlp_torch import train_model
from src.utils import RESULTS_DIR, SEED, write_json

GRID = {
    "hidden": [[16], [32, 16], [64, 32]],
    "activation": ["relu", "tanh"],
    "dropout": [0.0, 0.2],
    "lr": [0.001, 0.01],
}
REPEAT_SEEDS = [42, 43, 44]
VAL_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def configs():
    for values in itertools.product(*GRID.values()):
        yield dict(zip(GRID.keys(), values))


def _train(config, data, seed):
    return train_model(config, data["X_train"], data["y_train"],
                       data["X_val"], data["y_val"], seed=seed)[1]


def _row(result):
    return {"seed": result["seed"], "best_val_loss": result["best_val_loss"],
            "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
            **{f"val_{k}": result["val_metrics"][k] for k in VAL_KEYS}}


def run_grid(data):
    """Train all 24 configurations with seed 42 and select by best validation loss."""
    rows, all_configs = [], list(configs())
    for config in all_configs:
        result = _train(config, data, SEED)
        rows.append({"hidden": "-".join(map(str, config["hidden"])),
                     "activation": config["activation"], "dropout": config["dropout"],
                     "lr": config["lr"], "n_parameters": result["n_parameters"],
                     **_row(result)})
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "grid.csv", index=False)

    best = int(table["best_val_loss"].idxmin())
    config = all_configs[best]

    runs = [_row(_train(config, data, seed)) for seed in REPEAT_SEEDS]
    spread = {}
    for key in ("best_val_loss", "best_epoch", *(f"val_{k}" for k in VAL_KEYS)):
        values = np.array([r[key] for r in runs], dtype=float)
        spread[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1)),
                       "min": float(values.min()), "max": float(values.max())}
    chosen = {"selection_rule": "lowest validation loss across the grid, seed 42",
              "n_configs": len(table), "grid": GRID, "config": config,
              "n_parameters": int(table.loc[best, "n_parameters"]),
              "grid_result": rows[best], "seed_runs": runs, "seed_summary": spread}
    write_json(chosen, "best_config.json")
    return table, chosen
