"""
Shared data loading + fixed train/validation split for COMP 472 project.

Everyone on the team loads data ONLY through get_split() / load_test().
The split is created ONCE with make_split() and saved as index files in
data/splits/. Do not regenerate or edit those files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_SIZE = 0.2

# Paths are relative to the repo root (one level above src/), so this works
# no matter which folder you run your script from.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"

FILES = {
    "image": ("image_train.csv", "image_test.csv"),
    "sentiment": ("sentiment_train.csv", "sentiment_test.csv"),
}


def _check_task(task):
    if task not in FILES:
        raise ValueError(f"task must be 'image' or 'sentiment', got {task!r}")


def _split_features_labels(df):
    """Separate a dataframe into X (features), y (labels or None), ids."""
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64) if "label" in df.columns else None
    ids = df["id"].to_numpy()
    return X, y, ids


def load_task(task):
    """Load the full labelled training set for a task.

    Returns X (n_samples, n_features), y (n_samples,), ids (n_samples,).
    """
    _check_task(task)
    df = pd.read_csv(DATA_DIR / FILES[task][0])
    return _split_features_labels(df)


def load_test(task):
    """Load the unlabelled Kaggle test set. Returns X_test, ids."""
    _check_task(task)
    df = pd.read_csv(DATA_DIR / FILES[task][1])
    X, _, ids = _split_features_labels(df)
    return X, ids


def make_split(task, overwrite=False):
    """Create the fixed stratified 80/20 split ONCE and save row indices.

    Saves data/splits/{task}_train_idx.npy and {task}_val_idx.npy.
    Refuses to overwrite existing files unless overwrite=True.
    """
    _check_task(task)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = SPLIT_DIR / f"{task}_train_idx.npy"
    val_path = SPLIT_DIR / f"{task}_val_idx.npy"

    if train_path.exists() and not overwrite:
        print(f"[{task}] split already exists, not overwriting: {train_path}")
        return

    _, y, _ = load_task(task)
    all_idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        all_idx, test_size=VAL_SIZE, stratify=y, random_state=SEED
    )
    np.save(train_path, np.sort(train_idx))
    np.save(val_path, np.sort(val_idx))
    print(f"[{task}] saved split: {len(train_idx)} train / {len(val_idx)} val")


def get_split_indices(task):
    """Return the saved (train_idx, val_idx) arrays for a task."""
    _check_task(task)
    train_path = SPLIT_DIR / f"{task}_train_idx.npy"
    val_path = SPLIT_DIR / f"{task}_val_idx.npy"
    if not train_path.exists():
        raise FileNotFoundError(
            f"No split found at {train_path}. Pull the latest main branch "
            "(the split files are committed) - do not create your own."
        )
    return np.load(train_path), np.load(val_path)


def get_split(task):
    """What everyone calls: the fixed train/validation split.

    Returns X_train, X_val, y_train, y_val (raw, NOT standardized).
    Validation rows are always in the same order, so saved validation
    predictions from different models line up sample-by-sample.
    """
    X, y, _ = load_task(task)
    train_idx, val_idx = get_split_indices(task)
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def standardize(X_train, *others):
    """Z-score using mean/std from X_train ONLY (no data leakage).

    Usage: X_tr_s, X_val_s, X_test_s = standardize(X_tr, X_val, X_test)
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0  # constant features: avoid dividing by zero
    out = [(X_train - mean) / std] + [(X - mean) / std for X in others]
    return [a.astype(np.float32) for a in out]


def preprocess(method, X_train, *others):
    """Apply one preprocessing method. Anything learned uses X_train only.

    standard : z-score each feature (mean/std from train)
    raw      : leave features as they are
    l2       : scale each ROW to length 1 (no parameters learned)
    sqrt_l2  : square root then row L2 (for non-negative count-like features,
               e.g. the sparse image features; "Hellinger" normalization)
    """
    if method == "standard":
        return standardize(X_train, *others)
    arrays = [X_train, *others]
    if method == "raw":
        return [a.astype(np.float32) for a in arrays]
    if method == "sqrt_l2":
        arrays = [np.sqrt(np.clip(a, 0, None)) for a in arrays]
    elif method != "l2":
        raise ValueError(f"unknown preprocessing {method!r}")
    out = []
    for a in arrays:
        norm = np.linalg.norm(a, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        out.append((a / norm).astype(np.float32))
    return out