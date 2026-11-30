"""Stage 1 exploration: figures and key numbers (results/eda.json)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import save_fig, write_json

VALUES = (-1, 0, 1)


def class_balance_figure(summary):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(2)
    before = [summary["phishing"], summary["legitimate"]]
    after = [summary["phishing_after_dedup"], summary["legitimate_after_dedup"]]
    for offset, counts, name in ((-0.2, before, "before dedup"), (0.2, after, "after dedup")):
        ax.bar_label(ax.bar(x + offset, counts, 0.4, label=name))
    ax.set_xticks(x, ["phishing (1)", "legitimate (0)"])
    ax.set_ylabel("rows")
    ax.set_title("Class balance")
    ax.margins(y=0.2)
    ax.legend()
    save_fig(fig, "class_balance.png")
    return fig


def value_counts_table(data):
    """Counts of -1/0/1 per feature on the training split (unscaled)."""
    X = data["X_train_raw"]
    return pd.DataFrame({str(v): (X == v).sum(axis=0) for v in VALUES},
                        index=data["features"])


def value_counts_figure(table):
    fig, ax = plt.subplots(figsize=(8, 8))
    table.plot.barh(stacked=True, ax=ax, color=["firebrick", "goldenrod", "steelblue"])
    ax.invert_yaxis()
    ax.set_xlabel("training rows")
    ax.set_title("Feature value counts (-1 / 0 / 1), training split")
    ax.legend(title="value", bbox_to_anchor=(1.01, 1), loc="upper left")
    save_fig(fig, "feature_value_counts.png")
    return fig


def correlation_matrix(data):
    return pd.DataFrame(data["X_train_raw"], columns=data["features"]).corr()


def correlation_figure(corr):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ticks = np.arange(len(corr))
    ax.set_xticks(ticks, corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(ticks, corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Feature correlation, training split")
    save_fig(fig, "correlation_heatmap.png")
    return fig


def run_eda(data):
    """Produce all figures, write results/eda.json and return the numbers."""
    summary = data["summary"]
    table = value_counts_table(data)
    corr = correlation_matrix(data)
    for fig in (class_balance_figure(summary), value_counts_figure(table),
                correlation_figure(corr)):
        plt.close(fig)

    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    top_pairs = upper.reindex(upper.abs().sort_values(ascending=False).index)[:5]
    X = pd.DataFrame(data["X_train_raw"], columns=data["features"])
    label_corr = X.corrwith(pd.Series(data["y_train"]))
    top_label = label_corr.reindex(label_corr.abs().sort_values(ascending=False).index)

    numbers = {
        "rows_before_dedup": summary["rows"],
        "exact_duplicate_rows": summary["exact_duplicate_rows"],
        "duplicate_fraction": summary["exact_duplicate_rows"] / summary["rows"],
        "rows_after_dedup": summary["rows_after_dedup"],
        "unique_rows_with_conflicting_label": summary["unique_rows_with_conflicting_label"],
        "phishing_fraction_before_dedup": summary["phishing"] / summary["rows"],
        "phishing_fraction_after_dedup": summary["phishing_ratio_after_dedup"],
        "features_taking_value_0": int((table["0"] > 0).sum()),
        "top_feature_label_correlations": {k: float(v) for k, v in top_label[:8].items()},
        "correlation_thresholds_used": [0.05, 0.5],
        "features_with_abs_label_corr_below_0.05": int((label_corr.abs() < 0.05).sum()),
        "top_feature_pairs": [{"a": a, "b": b, "r": float(r)} for (a, b), r in top_pairs.items()],
        "feature_pairs_abs_r_above_0.5": int((upper.abs() > 0.5).sum()),
    }
    write_json(numbers, "eda.json")
    return numbers
