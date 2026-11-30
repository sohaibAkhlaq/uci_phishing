"""Offline demo: classify one website with the saved model and scaler.

    python demo.py --index 0                 # a sample from the test split
    python demo.py --features "-1,1,1,..."   # 30 values in {-1, 0, 1}
    python demo.py                           # interactive prompt
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from src.mlp_torch import load_checkpoint, predict_proba
from src.utils import DATA_DIR, MODELS_DIR, RESULTS_DIR

NAMES = {1: "phishing", 0: "legitimate"}


def parse_features(text, n_features):
    try:
        values = [int(v) for v in text.replace(",", " ").split()]
    except ValueError:
        raise ValueError("features must be integers") from None
    if len(values) != n_features:
        raise ValueError(f"expected {n_features} values, got {len(values)}")
    if any(v not in (-1, 0, 1) for v in values):
        raise ValueError("every value must be -1, 0 or 1")
    return np.array(values, dtype=float)


def test_sample(index):
    """Return (features, true label) for position `index` of the test split."""
    table, splits = DATA_DIR / "processed.csv", DATA_DIR / "splits.npz"
    if not table.exists() or not splits.exists():
        raise ValueError("data/ is missing; run `python -m src.data` once to create it")
    test = np.load(splits)["test"]
    if not 0 <= index < len(test):
        raise ValueError(f"index must be between 0 and {len(test) - 1}")
    row = pd.read_csv(table).iloc[test[index]]
    return row.drop("label").to_numpy(dtype=float), int(row["label"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--index", type=int, help="position in the test split")
    group.add_argument("--features", help="30 comma separated values")
    args = parser.parse_args(argv)

    model, ckpt = load_checkpoint(MODELS_DIR / "best_model.pt")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    n_features = ckpt["n_features"]

    index, text = args.index, args.features
    try:
        if index is None and text is None:
            entry = input(f"Test-split index, or {n_features} values: ").strip()
            if entry.isdigit():
                index = int(entry)
            else:
                text = entry
        if index is not None:
            x, true_label = test_sample(index)
        else:
            x, true_label = parse_features(text, n_features), None
    except (ValueError, EOFError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    probability = float(predict_proba(model, scaler.transform(x.reshape(1, -1)))[0])
    thresholds = [0.5]
    saved = RESULTS_DIR / "threshold.json"
    if saved.exists():
        thresholds.append(json.loads(saved.read_text(encoding="utf-8"))["chosen_threshold"])

    print("features:", ",".join(str(int(v)) for v in x))
    print(f"P(phishing) = {probability:.6f}")
    for t in thresholds:
        print(f"prediction at threshold {t:.3f}: {NAMES[int(probability >= t)]}")
    print("true label:", NAMES[true_label] if true_label is not None else "unknown")
    return 0


if __name__ == "__main__":
    sys.exit(main())
