"""Stage 2A experiments: results/stage2a.json and figures.

scikit-learn is used only for make_moons, which generates the demo data.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons

from src.perceptron import DeltaUnit, Perceptron
from src.utils import SEED, plot_boundary, save_fig, write_json

TRUTH_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
GATES = {"AND": np.array([0, 0, 0, 1]), "OR": np.array([0, 1, 1, 1]),
         "XOR": np.array([0, 1, 1, 0])}
LEARNING_RATES = [0.01, 0.1, 0.5, 1.0]


def pca2(X_train):
    """First two principal components of the training data (NumPy SVD)."""
    mean = X_train.mean(axis=0)
    _, _, vt = np.linalg.svd(X_train - mean, full_matrices=False)
    components = vt[:2]
    return (X_train - mean) @ components.T


def gate_experiments():
    out, models = {}, {}
    for name in ("AND", "OR"):
        y = GATES[name]
        m = Perceptron().fit(TRUTH_X, y, lr=0.1, epochs=100)
        models[name] = m
        out[name] = {"lr": 0.1, "targets": y, "predictions": m.predict(TRUTH_X),
                     "epochs_to_converge": m.converged_epoch,
                     "errors_per_epoch": m.errors_per_epoch, "weights": m.w, "bias": m.b}

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, name in zip(axes, ("AND", "OR")):
        plot_boundary(ax, models[name].predict, TRUTH_X, GATES[name],
                      f"{name}: converged in epoch {models[name].converged_epoch}")
    save_fig(fig, "perceptron_and_or.png")
    plt.close(fig)
    return out


def xor_experiment(epochs=100):
    y = GATES["XOR"]
    m = Perceptron().fit(TRUTH_X, y, lr=0.1, epochs=epochs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    plot_boundary(axes[0], m.predict, TRUTH_X, y, "XOR: final boundary")
    axes[1].plot(range(1, len(m.errors_per_epoch) + 1), m.errors_per_epoch, marker=".")
    axes[1].set(xlabel="epoch", ylabel="mistakes in epoch", ylim=(0, 4.5),
                title="XOR: mistakes never reach 0")
    save_fig(fig, "perceptron_xor.png")
    plt.close(fig)
    return {"lr": 0.1, "epochs_run": len(m.errors_per_epoch),
            "converged_epoch": m.converged_epoch,
            "max_errors_per_epoch": max(m.errors_per_epoch),
            "min_errors_per_epoch": min(m.errors_per_epoch),
            "errors_per_epoch": m.errors_per_epoch,
            "predictions": m.predict(TRUTH_X),
            "final_error_rate": m.error_rate(TRUTH_X, y)}


def lr_sweep(data, epochs=100):
    """Sweep lr on AND and on PCA-2 of the training split, for both initialisations."""
    X2 = pca2(data["X_train"])
    y = data["y_train"]
    out = {"real_data": "PCA-2 of scaled training split", "max_epochs": epochs,
           "AND": [], "pca2": []}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
    for col, init in enumerate(("zeros", "random")):
        for lr in LEARNING_RATES:
            for row, (key, Xd, yd, shuffle) in enumerate(
                    (("AND", TRUTH_X, GATES["AND"], False), ("pca2", X2, y, True))):
                m = Perceptron(init=init, seed=SEED, shuffle=shuffle).fit(Xd, yd, lr, epochs)
                out[key].append({"init": init, "lr": lr,
                                 "epochs_to_converge": m.converged_epoch,
                                 "epochs_run": len(m.errors_per_epoch),
                                 "final_training_error": m.error_rate(Xd, yd)})
                rates = np.array(m.errors_per_epoch) / len(yd)
                axes[row, col].plot(range(1, len(rates) + 1), rates, label=f"lr={lr}",
                                    alpha=0.8)
                axes[row, col].set_title(f"{key}, {init} init")
    # Reference: how much label information do two components carry at all?
    ref = DeltaUnit("sigmoid").fit(X2, y, lr=0.5, epochs=3000)
    out["pca2_sigmoid_unit_training_error"] = float(np.mean(ref.predict(X2) != y))
    out["majority_class_training_error"] = float(min(y.mean(), 1 - y.mean()))
    for ax in axes.ravel():
        ax.set(xlabel="epoch", ylabel="mistake rate in epoch")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "perceptron_lr_sweep.png")
    plt.close(fig)
    return out


def all_features_check(data, epochs=100):
    """Perceptron on all 30 features: how far does a linear boundary get?"""
    m = Perceptron(shuffle=True, seed=SEED).fit(data["X_train"], data["y_train"], 0.1, epochs)
    return {"lr": 0.1, "epochs_run": len(m.errors_per_epoch),
            "epochs_to_converge": m.converged_epoch,
            "final_training_error": m.error_rate(data["X_train"], data["y_train"]),
            "validation_accuracy": 1.0 - m.error_rate(data["X_val"], data["y_val"])}


def activation_experiment():
    X, y = make_moons(n_samples=200, noise=0.2, random_state=SEED)
    models = {
        "step": Perceptron(shuffle=True, seed=SEED).fit(X, y, lr=0.1, epochs=100),
        "sigmoid": DeltaUnit("sigmoid").fit(X, y, lr=1.0, epochs=3000),
        "linear": DeltaUnit("linear").fit(X, y, lr=0.1, epochs=3000),
    }
    out = {"dataset": "make_moons(n_samples=200, noise=0.2, random_state=42)",
           "n_samples": len(y), "noise": 0.2}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, m) in zip(axes, models.items()):
        fn = m.predict if name == "step" else m.output
        values = np.asarray(fn(X), dtype=float)
        shade = plot_boundary(ax, fn, X, y, f"{name} output")
        if name != "step":
            ax.contour(*_grid(X, fn), levels=[0.5], colors="black")
        fig.colorbar(shade, ax=ax)
        out[name] = {"training_accuracy": float(np.mean(m.predict(X) == y)),
                     "output_min": float(values.min()), "output_max": float(values.max()),
                     "outputs_outside_0_1": int(((values < 0) | (values > 1)).sum())}
    save_fig(fig, "activation_boundaries.png")
    plt.close(fig)
    return out


def _grid(X, fn, steps=200, pad=0.5):
    lo, hi = X.min(axis=0) - pad, X.max(axis=0) + pad
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], steps), np.linspace(lo[1], hi[1], steps))
    return xx, yy, fn(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)


def run_stage2a(data):
    results = {"seed": SEED, "gates": gate_experiments(), "xor": xor_experiment(),
               "lr_sweep": lr_sweep(data), "all_features": all_features_check(data),
               "activations": activation_experiment()}
    write_json(results, "stage2a.json")
    return results
