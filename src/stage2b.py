"""Stage 2B: XOR with a hidden layer versus a single layer (results/stage2b.json)."""
import matplotlib.pyplot as plt
import numpy as np

from src.mlp_numpy import MLP_NumPy
from src.utils import SEED, plot_boundary, save_fig, write_json

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0])
CONFIG = {"lr": 0.5, "epochs": 5000, "momentum": 0.9, "seed": SEED}


def _train(layers):
    net = MLP_NumPy(layers, seed=CONFIG["seed"])
    history = net.fit(XOR_X, XOR_Y, lr=CONFIG["lr"], epochs=CONFIG["epochs"],
                      momentum=CONFIG["momentum"])
    accuracy = float(np.mean(net.predict(XOR_X) == XOR_Y))
    return net, {"layers": layers, "probabilities": net.predict_proba(XOR_X),
                 "predictions": net.predict(XOR_X), "targets": XOR_Y,
                 "accuracy": accuracy, "final_loss": history["loss"][-1],
                 "loss_curve": history["loss"]}


def first_epoch_all_correct(layers):
    """First epoch after which all four XOR rows are classified correctly."""
    net = MLP_NumPy(layers, seed=CONFIG["seed"])
    for epoch in range(1, CONFIG["epochs"] + 1):
        net.fit(XOR_X, XOR_Y, lr=CONFIG["lr"], epochs=1, momentum=CONFIG["momentum"])
        if np.array_equal(net.predict(XOR_X), XOR_Y):
            return epoch
    return None


def run_stage2b():
    mlp, mlp_res = _train([2, 4, 1])
    single, single_res = _train([2, 1])
    mlp_res["first_epoch_all_correct"] = first_epoch_all_correct([2, 4, 1])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(mlp_res["loss_curve"], label="MLP [2,4,1]")
    axes[0].plot(single_res["loss_curve"], label="single layer [2,1]")
    axes[0].axhline(np.log(2), color="grey", ls="--", lw=1, label="ln 2")
    axes[0].set(xlabel="epoch", ylabel="BCE loss", title="XOR training loss", yscale="log")
    axes[0].legend()
    plot_boundary(axes[1], mlp.predict_proba, XOR_X, XOR_Y, "MLP [2,4,1] output")
    plot_boundary(axes[2], single.predict_proba, XOR_X, XOR_Y, "single layer output")
    save_fig(fig, "mlp_xor.png")
    plt.close(fig)

    results = {"config": CONFIG, "mlp": mlp_res, "single_layer": single_res}
    write_json(results, "stage2b.json")
    return results
