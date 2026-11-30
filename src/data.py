"""Load, recode, deduplicate, split and scale UCI Phishing Websites (id 327).

Library docs used: ucimlrepo.fetch_ucirepo; scikit-learn train_test_split and
StandardScaler; joblib.dump.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import DATA_DIR, MODELS_DIR, SEED, write_json

TARGET = "label"
RAW_TARGET = "Result"
DATASET_ID = 327
SPLIT_PERCENT = {"train": 70, "val": 15, "test": 15}


def load_raw(cache=True):
    """Return the raw table: 30 feature columns plus 'Result' in {-1, +1}.

    The first call downloads from UCI and caches data/raw.csv so later runs
    work offline.
    """
    path = DATA_DIR / "raw.csv"
    if cache and path.exists():
        return pd.read_csv(path)
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=DATASET_ID)
    X, y = ds.data.features, ds.data.targets
    df = X.copy()
    df[RAW_TARGET] = y.iloc[:, 0].to_numpy()
    if df.shape[1] != 31:
        raise ValueError(f"Expected 30 features + target, got {df.shape[1]} columns")
    if not df.drop(columns=RAW_TARGET).isin([-1, 0, 1]).all().all():
        raise ValueError("Features must take values in {-1, 0, 1}")
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(path, index=False)
    return df


def recode(df):
    """Map -1 (phishing) -> 1 and +1 (legitimate) -> 0 into column 'label'."""
    if not df[RAW_TARGET].isin([-1, 1]).all():
        raise ValueError("Target must take values in {-1, +1}")
    out = df.drop(columns=RAW_TARGET).copy()
    out[TARGET] = (df[RAW_TARGET] == -1).astype(int)
    return out


def duplicate_summary(df):
    """Counts taken BEFORE deduplication (df must already be recoded)."""
    features = [c for c in df.columns if c != TARGET]
    unique_rows = df.drop_duplicates()
    # Feature vectors that survive dedup with both labels attached.
    conflicting = unique_rows.duplicated(subset=features, keep=False)
    return {
        "rows": int(len(df)),
        "phishing": int((df[TARGET] == 1).sum()),
        "legitimate": int((df[TARGET] == 0).sum()),
        # copies beyond the first occurrence (these are the rows dropped)
        "exact_duplicate_rows": int(df.duplicated().sum()),
        # every row whose (features, label) appears at least twice
        "rows_in_duplicate_groups": int(df.duplicated(keep=False).sum()),
        "unique_rows_with_conflicting_label": int(conflicting.sum()),
    }


def deduplicate(df):
    """Drop exact (features, label) duplicates, keeping the first one."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def make_splits(y, seed=SEED):
    """Stratified 70/15/15 split. Returns dict of index arrays."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def fit_scaler(X_train, path=None):
    """Fit a StandardScaler on the training split only and optionally save it."""
    scaler = StandardScaler().fit(X_train)
    if path is not None:
        path.parent.mkdir(exist_ok=True)
        joblib.dump(scaler, path)
    return scaler


def prepare(seed=SEED, save=True):
    """Run the whole pipeline.

    With save=True it writes results/data_summary.json, data/splits.npz,
    data/processed.csv and models/scaler.joblib.
    Returns a dict with scaled arrays, raw (unscaled) arrays and metadata.
    """
    full = recode(load_raw())
    summary = duplicate_summary(full)
    df = deduplicate(full)
    features = [c for c in df.columns if c != TARGET]
    X = df[features].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=int)
    splits = make_splits(y, seed)
    scaler = fit_scaler(X[splits["train"]], MODELS_DIR / "scaler.joblib" if save else None)

    summary.update({
        "dataset_id": DATASET_ID,
        "feature_values": [-1, 0, 1],
        "label_mapping_raw_to_model": {"-1": 1, "1": 0},
        "split_percent": SPLIT_PERCENT,
        "seed": seed,
        "n_features": len(features),
        "rows_after_dedup": int(len(df)),
        "phishing_after_dedup": int(y.sum()),
        "legitimate_after_dedup": int((y == 0).sum()),
        "phishing_ratio_after_dedup": float(y.mean()),
        "splits": {
            name: {"rows": int(len(i)), "phishing": int(y[i].sum()),
                   "legitimate": int((y[i] == 0).sum()),
                   "phishing_ratio": float(y[i].mean())}
            for name, i in splits.items()
        },
    })
    if save:
        write_json(summary, "data_summary.json")
        DATA_DIR.mkdir(exist_ok=True)
        np.savez(DATA_DIR / "splits.npz", **splits)
        df.to_csv(DATA_DIR / "processed.csv", index=False)

    out = {"features": features, "df": df, "splits": splits, "scaler": scaler,
           "summary": summary, "y_all": y}
    for name, i in splits.items():
        out[f"X_{name}"] = scaler.transform(X[i])
        out[f"X_{name}_raw"] = X[i]
        out[f"y_{name}"] = y[i]
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(prepare()["summary"], indent=2))
