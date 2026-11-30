"""Learning curves, error analysis (from saved predictions) and feature-group ablation."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.mlp_torch import train_model
from src.utils import RESULTS_DIR, SEED, read_json, save_fig, write_json

# 1-based column ranges, following the dataset's documented feature categories
FEATURE_GROUPS = {"address_bar": (1, 12), "abnormal": (13, 18),
                  "html_javascript": (19, 23), "domain": (24, 30)}


def learning_curves():
    """Plot train_history.json and summarise the gap after the best epoch."""
    run = read_json("train_history.json")
    h, best = run["history"], run["best_epoch"]
    epochs = np.arange(1, len(h["val_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, kind, label in zip(axes, ("loss", "acc"), ("BCE loss", "accuracy")):
        ax.plot(epochs, h[f"train_{kind}"], label="train")
        ax.plot(epochs, h[f"val_{kind}"], label="validation")
        ax.axvline(best, ls="--", color="black", label=f"best val loss (epoch {best})")
        ax.set(xlabel="epoch", ylabel=label, title=label)
        ax.legend()
    save_fig(fig, "learning_curves.png")
    plt.close(fig)

    b = best - 1
    summary = {"best_epoch": best, "epochs_run": run["epochs_run"]}
    for key in ("train_loss", "val_loss", "train_acc", "val_acc"):
        summary[f"{key}_at_best"] = h[key][b]
        summary[f"{key}_at_last"] = h[key][-1]
    summary["loss_gap_at_best"] = h["val_loss"][b] - h["train_loss"][b]
    summary["loss_gap_at_last"] = h["val_loss"][-1] - h["train_loss"][-1]
    write_json(summary, "learning_curves.json")
    return summary


def error_analysis(data, n_each=5):
    """List the most confident mistakes at threshold 0.5. No model is re-run."""
    preds = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    X = pd.DataFrame(data["X_test_raw"].astype(int), columns=data["features"])
    table = pd.concat([preds, X], axis=1)
    table["predicted"] = (table["probability"] >= 0.5).astype(int)
    wrong = table[table["predicted"] != table["y_true"]]
    false_pos = wrong[wrong["y_true"] == 0].sort_values("probability", ascending=False)
    false_neg = wrong[wrong["y_true"] == 1].sort_values("probability")

    picked = pd.concat([false_neg.head(n_each), false_pos.head(n_each)])
    picked.insert(0, "error_type", np.where(picked["y_true"] == 1,
                                            "false negative", "false positive"))
    picked.to_csv(RESULTS_DIR / "error_examples.csv", index=False)

    # errors whose exact feature vector also occurs with the opposite label
    df = data["df"]
    mixed = df.groupby(data["features"])["label"].transform("nunique") > 1
    ambiguous_rows = set(np.flatnonzero(mixed.to_numpy()).tolist())

    def group_means(frame):
        cols = ["sslfinal_state", "url_of_anchor"]
        return {c: float(frame[c].mean()) for c in cols}

    summary = {
        "threshold": 0.5, "n_test": int(len(table)), "n_errors": int(len(wrong)),
        "false_negatives": int(len(false_neg)), "false_positives": int(len(false_pos)),
        "errors_with_conflicting_twin": int(wrong["row_index"].isin(ambiguous_rows).sum()),
        "errors_with_probability_0.2_to_0.8": int(wrong["probability"].between(0.2, 0.8).sum()),
        "mean_feature_values": {
            "all_phishing": group_means(table[table["y_true"] == 1]),
            "all_legitimate": group_means(table[table["y_true"] == 0]),
            "false_negatives": group_means(false_neg),
            "false_positives": group_means(false_pos),
        },
    }
    write_json(summary, "error_summary.json")
    return picked, summary


def ablation(data, config):
    """Remove one feature group at a time, retrain with seed 42, compare val loss."""
    def fit(keep):
        result = train_model(config, data["X_train"][:, keep], data["y_train"],
                             data["X_val"][:, keep], data["y_val"], seed=SEED)[1]
        return {"n_features": int(len(keep)), "best_val_loss": result["best_val_loss"],
                "best_epoch": result["best_epoch"],
                "val_accuracy": result["val_metrics"]["accuracy"],
                "val_recall": result["val_metrics"]["recall"]}

    n = len(data["features"])
    baseline = fit(np.arange(n))
    groups = {}
    for name, (first, last) in FEATURE_GROUPS.items():
        removed = np.arange(first - 1, last)
        res = fit(np.setdiff1d(np.arange(n), removed))
        res["removed_features"] = [data["features"][i] for i in removed]
        res["val_loss_change"] = res["best_val_loss"] - baseline["best_val_loss"]
        groups[name] = res
    out = {"seed": SEED, "config": config, "data": "validation only",
           "baseline_all_features": baseline, "without_group": groups}
    write_json(out, "ablation.json")
    return out
