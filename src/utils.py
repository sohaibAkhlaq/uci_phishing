"""Shared helpers: paths, seeding, result writers and plotting."""
import json
import random
from pathlib import Path

import numpy as np

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"


def set_seed(seed=SEED):
    """Seed python, numpy and (if installed) torch, and log the seed used."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    print(f"[seed] {seed}")


def _to_builtin(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Cannot serialise {type(obj)}")


def write_json(obj, name):
    """Write obj to results/<name> and return the path."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(obj, indent=2, default=_to_builtin), encoding="utf-8")
    return path


def read_json(name):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def save_fig(fig, name):
    """Save a matplotlib figure to figures/<name>."""
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path


def plot_boundary(ax, predict_fn, X, y, title="", steps=200, pad=0.5):
    """Shade predict_fn over a 2-D grid and overlay the labelled points."""
    lo, hi = X.min(axis=0) - pad, X.max(axis=0) + pad
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], steps), np.linspace(lo[1], hi[1], steps))
    zz = np.asarray(predict_fn(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)
    shade = ax.contourf(xx, yy, zz, levels=20, cmap="coolwarm", alpha=0.6)
    for label, marker in ((0, "o"), (1, "s")):
        pts = X[np.asarray(y).ravel() == label]
        ax.scatter(pts[:, 0], pts[:, 1], marker=marker, edgecolor="black",
                   color="navy" if label == 0 else "darkred", label=f"class {label}", s=25)
    ax.set_title(title)
    return shade
