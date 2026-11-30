"""Projector summary: print the saved results. Nothing is trained or re-evaluated.

    python present.py
"""
import pandas as pd

from src.utils import RESULTS_DIR, read_json


def heading(text):
    print(f"\n{'=' * 64}\n{text}\n{'=' * 64}")


def main():
    data = read_json("data_summary.json")
    stage2a = read_json("stage2a.json")
    stage2b = read_json("stage2b.json")
    best = read_json("best_config.json")
    test = read_json("test_metrics.json")

    heading("1. DATA (UCI Phishing Websites)")
    print(f"Rows {data['rows']}  ->  {data['rows_after_dedup']} after removing "
          f"{data['exact_duplicate_rows']} duplicates")
    for name, s in data["splits"].items():
        print(f"  {name:5s} {s['rows']:5d} rows   phishing {s['phishing_ratio']:.1%}")

    heading("2. PERCEPTRON AND MLP FROM SCRATCH (NumPy)")
    for gate, r in stage2a["gates"].items():
        print(f"{gate:3s}  predictions {r['predictions']}  converged in epoch {r['epochs_to_converge']}")
    x = stage2a["xor"]
    print(f"XOR  perceptron: converged = {x['converged_epoch'] is not None} "
          f"after {x['epochs_run']} epochs")
    print(f"XOR  MLP [2,4,1]: predictions {stage2b['mlp']['predictions']}  "
          f"accuracy {stage2b['mlp']['accuracy']:.0%}")
    print(f"XOR  single layer: accuracy {stage2b['single_layer']['accuracy']:.0%}")

    heading("3. CHOSEN PYTORCH MODEL (selected on validation only)")
    c = best["config"]
    print(f"hidden {c['hidden']}  activation {c['activation']}  dropout {c['dropout']}  "
          f"lr {c['lr']}  parameters {best['n_parameters']}")

    heading(f"4. TEST RESULTS ({test['n_test']} unseen websites, evaluated once)")
    rows = {"threshold 0.5": test["test_at_0.5"],
            "chosen threshold": test["test_at_chosen_threshold"]}
    names = ("threshold", "accuracy", "precision", "recall", "f1", "roc_auc")
    table = pd.DataFrame({k: {n: r[n] for n in names} for k, r in rows.items()})
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    cm = test["test_at_0.5"]["confusion"]
    print("\nConfusion matrix at threshold 0.5")
    print(pd.DataFrame([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]],
                       index=["actual phishing", "actual legitimate"],
                       columns=["said phishing", "said legitimate"]).to_string())
    print(f"\nPerceptron on all features, validation accuracy: "
          f"{stage2a['all_features']['validation_accuracy']:.1%}")
    print(f"PyTorch MLP, validation accuracy               : "
          f"{read_json('threshold.json')['validation_at_0.5']['accuracy']:.1%}")

    # examples picked from the predictions saved during the single evaluation
    preds = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    phishing, legit = preds[preds.y_true == 1], preds[preds.y_true == 0]
    examples = {
        "phishing caught": phishing.loc[phishing.probability.idxmax()],
        "legitimate accepted": legit.loc[legit.probability.idxmin()],
        "phishing missed": phishing.loc[phishing.probability.idxmin()],
    }
    heading("5. LIVE DEMO COMMANDS")
    for label, row in examples.items():
        print(f"python demo.py --index {int(row.test_position):<4d}  # {label}")


if __name__ == "__main__":
    main()
