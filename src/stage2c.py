"""Stage 2C: hand-checked backprop, momentum and adaptive learning rate."""
import math

import matplotlib.pyplot as plt
import numpy as np

from src.mlp_numpy import MLP_NumPy
from src.utils import save_fig, write_json

# ---------------------------------------------------------------- hand check
X_HAND, Y_HAND, LR_HAND = (1.0, 0.5), 1.0, 0.5
START = {"w1": 0.1, "w2": 0.2, "w3": 0.3, "w4": 0.4, "w5": 0.5, "w6": -0.6,
         "b1": 0.1, "b2": -0.1, "b3": 0.2}


def hand_calculation():
    """The same equations as the notebook derivation, written scalar by scalar.

    Deliberately independent of MLP_NumPy (math module only).
    """
    p = START
    x1, x2 = X_HAND
    sig = lambda z: 1.0 / (1.0 + math.exp(-z))
    z1 = p["w1"] * x1 + p["w2"] * x2 + p["b1"]
    z2 = p["w3"] * x1 + p["w4"] * x2 + p["b2"]
    h1, h2 = sig(z1), sig(z2)
    z3 = p["w5"] * h1 + p["w6"] * h2 + p["b3"]
    yhat = sig(z3)
    loss = -(Y_HAND * math.log(yhat) + (1 - Y_HAND) * math.log(1 - yhat))
    d3 = yhat - Y_HAND
    d1 = d3 * p["w5"] * h1 * (1 - h1)
    d2 = d3 * p["w6"] * h2 * (1 - h2)
    grad = {"w1": d1 * x1, "w2": d1 * x2, "w3": d2 * x1, "w4": d2 * x2,
            "w5": d3 * h1, "w6": d3 * h2, "b1": d1, "b2": d2, "b3": d3}
    forward = {"z1": z1, "z2": z2, "h1": h1, "h2": h2, "z3": z3, "yhat": yhat,
               "loss": loss, "delta1": d1, "delta2": d2, "delta3": d3}
    updated = {k: p[k] - LR_HAND * grad[k] for k in p}
    return {"forward": forward, "grad": grad, "updated": updated}


def _named(W, b):
    """Map MLP_NumPy arrays onto the names used in the derivation."""
    return {"w1": W[0][0, 0], "w2": W[0][1, 0], "w3": W[0][0, 1], "w4": W[0][1, 1],
            "w5": W[1][0, 0], "w6": W[1][1, 0],
            "b1": b[0][0], "b2": b[0][1], "b3": b[1][0]}


def code_calculation():
    """The same quantities from MLP_NumPy with the fixed weights."""
    p = START
    net = MLP_NumPy([2, 2, 1])
    net.set_weights(
        [[[p["w1"], p["w3"]], [p["w2"], p["w4"]]], [[p["w5"]], [p["w6"]]]],
        [[p["b1"], p["b2"]], [p["b3"]]])
    X, y = np.array([X_HAND]), np.array([Y_HAND])
    loss = net.loss(X, y)
    dW, db = net.backward(X, y)
    z_hidden, z_out = net.pre_activations
    forward = {"z1": z_hidden[0, 0], "z2": z_hidden[0, 1],
               "h1": net.activations[1][0, 0], "h2": net.activations[1][0, 1],
               "z3": z_out[0, 0], "yhat": net.activations[2][0, 0], "loss": loss}
    grad = _named(dW, db)
    net.step(LR_HAND)
    return {"forward": forward, "grad": grad, "updated": _named(net.W, net.b),
            "loss_after_update": net.loss(X, y)}


def run_handcheck(tol=1e-8):
    hand, code = hand_calculation(), code_calculation()
    max_diff = 0.0
    for group in ("forward", "grad", "updated"):
        for key, value in code[group].items():
            diff = abs(value - hand[group][key])
            assert diff < tol, f"{group}.{key}: hand {hand[group][key]} code {value}"
            max_diff = max(max_diff, diff)
    result = {"x": X_HAND, "y": Y_HAND, "lr": LR_HAND, "start": START, "hand": hand,
              "code": code, "tolerance": tol, "max_abs_difference": max_diff,
              "all_equal_within_tolerance": True}
    write_json(result, "handcheck.json")
    return result


# ------------------------------------------------- optimisation on real data
SEEDS = [0, 1, 2, 3, 4]
LAYERS = [30, 16, 1]
EPOCHS, BATCH, LR, ADAPTIVE_LR = 100, 64, 0.05, 0.01
TARGET_LOSS = 0.2


def _run_seeds(data, lr, momentum=0.0, optimizer="sgd"):
    runs = []
    for seed in SEEDS:
        net = MLP_NumPy(LAYERS, seed=seed, optimizer=optimizer)
        h = net.fit(data["X_train"], data["y_train"], lr=lr, epochs=EPOCHS,
                    momentum=momentum, batch_size=BATCH,
                    X_val=data["X_val"], y_val=data["y_val"])
        val = h["val_loss"]
        runs.append({"seed": seed, "train_loss": h["loss"], "val_loss": val,
                     "final_train_loss": h["loss"][-1], "final_val_loss": val[-1],
                     "best_val_loss": min(val), "best_val_epoch": int(np.argmin(val)) + 1})
    summary = {}
    for key in ("final_train_loss", "final_val_loss", "best_val_loss", "best_val_epoch"):
        values = np.array([r[key] for r in runs], dtype=float)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1))
    # epochs needed for the mean training loss to reach a common target
    mean_train = np.mean([r["train_loss"] for r in runs], axis=0)
    below = np.flatnonzero(mean_train <= TARGET_LOSS)
    summary["epochs_to_mean_train_loss_0.2"] = int(below[0]) + 1 if len(below) else None
    return {"lr": lr, "momentum": momentum, "optimizer": optimizer,
            "runs": runs, "summary": summary}


def _plot_comparison(variants, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = np.arange(1, EPOCHS + 1)
    for ax, key, title in zip(axes, ("train_loss", "val_loss"),
                              ("training loss", "validation loss")):
        for label, res in variants.items():
            curves = np.array([r[key] for r in res["runs"]])
            mean = curves.mean(axis=0)
            line, = ax.plot(epochs, mean, label=label)
            ax.fill_between(epochs, curves.min(axis=0), curves.max(axis=0),
                            alpha=0.25, color=line.get_color())
        ax.set(xlabel="epoch", ylabel="BCE", title=f"{title}: mean and min-max over 5 seeds")
        ax.legend()
    save_fig(fig, name)
    plt.close(fig)


def _config():
    return {"layers": LAYERS, "seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH,
            "train_loss_target": TARGET_LOSS}


def run_optimisation(data):
    """Momentum and adaptive-rate experiments; validation data only, no test."""
    plain = _run_seeds(data, LR, momentum=0.0)
    heavy = _run_seeds(data, LR, momentum=0.9)
    rms = _run_seeds(data, ADAPTIVE_LR, optimizer="rmsprop")

    momentum = {"config": _config(), "momentum_0.0": plain, "momentum_0.9": heavy}
    adaptive = {"config": {**_config(), "rho": 0.9, "eps": 1e-8},
                "fixed_lr_0.05": plain, "rmsprop_lr_0.01": rms}
    write_json(momentum, "momentum.json")
    write_json(adaptive, "adaptive.json")
    _plot_comparison({"momentum 0.0": plain, "momentum 0.9": heavy}, "momentum.png")
    _plot_comparison({"fixed lr 0.05": plain, "RMSProp lr 0.01": rms}, "adaptive.png")
    return {"momentum": momentum, "adaptive": adaptive}
