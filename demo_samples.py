"""Demo on ready-made sample websites (samples/demo_samples.csv).

    python demo_samples.py                          # table of all samples
    python demo_samples.py --show 1                 # one sample with its 30 features
    python demo_samples.py --whatif 1 sslfinal_state=1
    python demo_samples.py --rebuild                # recreate the CSV

The samples are real rows of the test split, picked to show each kind of outcome
(including mistakes), so they are NOT a measure of accuracy. The model and the
threshold were fixed before; this script changes nothing.
"""
import argparse
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from src.mlp_torch import load_checkpoint, predict_proba
from src.utils import DATA_DIR, MODELS_DIR, RESULTS_DIR, ROOT, read_json

warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

SAMPLES = ROOT / "samples" / "demo_samples.csv"
META = ["sample", "case", "test_position", "true_label"]
NAMES = {1: "PHISHING", 0: "legitimate"}


def rebuild():
    """Pick one test row for each kind of outcome from the saved predictions."""
    preds = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    t = read_json("threshold.json")["chosen_threshold"]
    p, phishing = preds["probability"], preds["y_true"] == 1

    def pick(mask, how):
        group = preds[mask].sort_values("probability")
        position = {"low": 0, "mid": len(group) // 2, "high": len(group) - 1}[how]
        return int(group.iloc[position]["test_position"])

    cases = [
        ("Clear phishing", pick(phishing, "high")),
        ("Typical phishing", pick(phishing & (p >= 0.5), "mid")),
        ("Clear legitimate", pick(~phishing, "low")),
        ("Typical legitimate", pick(~phishing & (p < 0.5), "mid")),
        ("Phishing caught only by lower threshold", pick(phishing & (p >= t) & (p < 0.5), "mid")),
        ("False alarm only at lower threshold", pick(~phishing & (p >= t) & (p < 0.5), "mid")),
        ("Missed phishing (model mistake)", pick(phishing, "low")),
        ("False alarm (model mistake)", pick(~phishing, "high")),
    ]
    table = pd.read_csv(DATA_DIR / "processed.csv")
    test_rows = np.load(DATA_DIR / "splits.npz")["test"]
    rows = []
    for number, (case, position) in enumerate(cases, start=1):
        row = table.iloc[test_rows[position]]
        rows.append({"sample": number, "case": case, "test_position": position,
                     "true_label": int(row["label"]),
                     **row.drop("label").astype(int).to_dict()})
    SAMPLES.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(SAMPLES, index=False)
    print(f"wrote {SAMPLES}")


def load():
    model, _ = load_checkpoint(MODELS_DIR / "best_model.pt")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    samples = pd.read_csv(SAMPLES)
    features = [c for c in samples.columns if c not in META]

    def score(values):
        return predict_proba(model, scaler.transform(np.asarray(values, dtype=float)))

    return samples, features, score


def show_all():
    samples, features, score = load()
    t = read_json("threshold.json")["chosen_threshold"]
    probs = score(samples[features].to_numpy())
    print(f"{'#':<3}{'case':<42}{'truth':<12}{'P(phish)':>9}  {'at 0.500':<12}{'at ' + f'{t:.3f}':<12}")
    print("-" * 90)
    for (_, row), prob in zip(samples.iterrows(), probs):
        print(f"{row['sample']:<3}{row['case']:<42}{NAMES[row['true_label']]:<12}{prob:>9.4f}  "
              f"{NAMES[int(prob >= 0.5)]:<12}{NAMES[int(prob >= t)]:<12}")
    print("\nHand-picked to show every kind of outcome. "
          f"Accuracy on all test rows: {read_json('test_metrics.json')['test_at_0.5']['accuracy']:.1%}")


def one(number, changes=()):
    samples, features, score = load()
    match = samples[samples["sample"] == number]
    if match.empty:
        raise ValueError(f"sample number must be 1 to {len(samples)}")
    row = match.iloc[0]
    values = row[features].to_numpy(dtype=float)
    before = float(score(values.reshape(1, -1))[0])
    print(f"Sample {number}: {row['case']}   true label: {NAMES[row['true_label']]}")
    if not changes:
        for name in features:
            print(f"  {name:<30}{int(row[name]):>3}")
        print(f"P(phishing) = {before:.4f}  ->  {NAMES[int(before >= 0.5)]} (threshold 0.5)")
        return
    new = values.copy()
    for item in changes:
        name, sep, value = item.partition("=")
        if not sep or name not in features or value not in ("-1", "0", "1"):
            raise ValueError(f"use feature=value with value -1, 0 or 1; got '{item}'")
        print(f"  change {name}: {int(new[features.index(name)])} -> {value}")
        new[features.index(name)] = int(value)
    after = float(score(new.reshape(1, -1))[0])
    print(f"before: P(phishing) = {before:.4f}  ->  {NAMES[int(before >= 0.5)]}")
    print(f"after : P(phishing) = {after:.4f}  ->  {NAMES[int(after >= 0.5)]}")
    print("What-if only: the changed row is not a real website.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--show", type=int, metavar="N")
    group.add_argument("--whatif", nargs="+", metavar=("N", "feature=value"))
    group.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.rebuild:
            rebuild()
        elif args.show is not None:
            one(args.show)
        elif args.whatif:
            if len(args.whatif) < 2:
                raise ValueError("give a sample number and at least one feature=value")
            one(int(args.whatif[0]), args.whatif[1:])
        else:
            show_all()
    except (ValueError, FileNotFoundError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
