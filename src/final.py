"""Final training and the single test-set evaluation.

Order of operations in run_final():
  1. train the chosen configuration, keeping the best checkpoint;
  2. restore it and pick a threshold on VALIDATION only;
  3. compute test probabilities ONCE and report them at 0.5 and at that threshold;
  4. write results/test_metrics.json and append one line to the log.
If results already exist they are loaded, and the test split is not evaluated again.
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import metrics
from src.mlp_torch import predict_proba, train_model
from src.utils import FIGURES_DIR, MODELS_DIR, RESULTS_DIR, SEED

THRESHOLD_RULE = ("maximise F2 on validation (recall weighted over precision because a missed "
                  "phishing site costs more); among ties take the threshold closest to 0.5")


def precision_recall_points(y, probs):
    """One row per candidate threshold; thresholds are midpoints between scores."""
    scores = np.unique(probs)
    thresholds = np.concatenate([[scores[0] / 2], (scores[:-1] + scores[1:]) / 2])
    rows = []
    for t in thresholds:
        pred = (probs >= t).astype(int)
        rows.append({"threshold": float(t), "precision": metrics.precision(y, pred),
                     "recall": metrics.recall(y, pred), "f2": metrics.fbeta(y, pred, 2.0)})
    return pd.DataFrame(rows)


def choose_threshold(y_val, p_val):
    table = precision_recall_points(y_val, p_val)
    tied = table[np.isclose(table["f2"], table["f2"].max(), rtol=0, atol=1e-12)]
    best = tied.loc[(tied["threshold"] - 0.5).abs().idxmin()]
    return float(best["threshold"]), table


def _pr_figure(table, chosen, at_half, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(table["recall"], table["precision"])
    for name, m, marker in (("threshold 0.5", at_half, "o"), ("max-F2 threshold", chosen, "*")):
        axes[0].scatter(m["recall"], m["precision"], marker=marker, s=90, zorder=3,
                        label=f"{name} ({m['threshold']:.3f})")
    axes[0].set(xlabel="recall", ylabel="precision", title="Validation precision-recall")
    axes[0].legend()
    axes[1].plot(table["threshold"], table["f2"])
    axes[1].axvline(chosen["threshold"], ls="--", color="black", label="chosen")
    axes[1].set(xlabel="threshold", ylabel="F2", title="Validation F2 by threshold")
    axes[1].legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def run_final(data, config, results_dir=RESULTS_DIR, models_dir=MODELS_DIR,
              figures_dir=FIGURES_DIR):
    """Return the content of test_metrics.json, creating it on the first call only."""
    results_dir, models_dir, figures_dir = map(Path, (results_dir, models_dir, figures_dir))
    metrics_path = results_dir / "test_metrics.json"
    log_path = results_dir / "test_eval_log.txt"
    checkpoint = models_dir / "best_model.pt"

    if metrics_path.exists():
        saved = json.loads(metrics_path.read_text(encoding="utf-8"))
        if saved["config"] != config:
            raise RuntimeError("test_metrics.json belongs to a different configuration; "
                               "the test set must not be re-used to compare models")
        print(f"Test set already evaluated at {saved['evaluated_at']}; loading saved results.")
        return saved
    if log_path.exists():
        raise RuntimeError(f"{log_path.name} shows a previous test evaluation but "
                           "test_metrics.json is missing; refusing to evaluate again")
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1-2: train, restore best checkpoint, choose the threshold on validation
    model, train_result = train_model(config, data["X_train"], data["y_train"],
                                      data["X_val"], data["y_val"], seed=SEED,
                                      checkpoint_path=checkpoint)
    _write(results_dir / "train_history.json", train_result)

    p_val = predict_proba(model, data["X_val"])
    threshold, pr_table = choose_threshold(data["y_val"], p_val)
    val_half = metrics.report_dict(data["y_val"], p_val, 0.5)
    val_chosen = metrics.report_dict(data["y_val"], p_val, threshold)
    pr_table.to_csv(results_dir / "val_precision_recall.csv", index=False)
    _write(results_dir / "threshold.json",
           {"rule": THRESHOLD_RULE, "chosen_threshold": threshold,
            "validation_at_0.5": val_half, "validation_at_chosen": val_chosen})
    _pr_figure(pr_table, val_chosen, val_half, figures_dir / "pr_curve.png")

    # 3: the one and only pass over the test split
    y_test = data["y_test"]
    p_test = predict_proba(model, data["X_test"])
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    result = {"evaluated_at": stamp, "seed": SEED, "config": config,
              "checkpoint_epoch": train_result["best_epoch"],
              "checkpoint_sha256": digest, "n_test": int(len(y_test)),
              "test_at_0.5": metrics.report_dict(y_test, p_test, 0.5),
              "test_at_chosen_threshold": metrics.report_dict(y_test, p_test, threshold),
              "threshold_rule": THRESHOLD_RULE}

    # 4: persist predictions, metrics and the log entry
    predictions = pd.DataFrame({"test_position": np.arange(len(y_test)),
                                "row_index": data["splits"]["test"],
                                "y_true": y_test, "probability": p_test})
    predictions.to_csv(results_dir / "test_predictions.csv", index=False)
    _write(metrics_path, result)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"{stamp} test split evaluated; checkpoint_sha256={digest} "
                  f"threshold_from_validation={threshold:.6f}\n")
    print(f"Test set evaluated once at {stamp}.")
    return result
