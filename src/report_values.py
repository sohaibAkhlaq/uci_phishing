"""Numbers the report derives from saved results (results/derived.json).

Reads only files in results/; no data split is re-evaluated.
"""
from src.utils import read_json, write_json


def derive():
    test = read_json("test_metrics.json")
    half = test["test_at_0.5"]["confusion"]
    chosen = test["test_at_chosen_threshold"]["confusion"]
    out = {
        "source": "computed from test_metrics.json",
        "fewer_false_negatives_at_chosen_threshold": half["FN"] - chosen["FN"],
        "more_false_positives_at_chosen_threshold": chosen["FP"] - half["FP"],
    }
    write_json(out, "derived.json")
    return out


if __name__ == "__main__":
    print(derive())
