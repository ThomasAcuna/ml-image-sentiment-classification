"""COMP 472 - K-Means Clustering Experiments.

Run from the project root:

    python -m experiments.clustering_experiments --experiment 1
    python -m experiments.clustering_experiments --experiment 2
    python -m experiments.clustering_experiments --experiment 3

Run all experiments:
    python -m experiments.clustering_experiments --experiment all

K-Means is implemented from scratch in src/kmeans.py.
True labels are used ONLY for evaluating clusters, never for fitting.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from src import kmeans


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "sentiment_train.csv"
RESULTS_DIR = PROJECT_ROOT / "results" / "clustering"

RANDOM_STATE = 42
MAX_ITER = 100
TOL = 1e-4
N_INIT = 5
BATCH_SIZE = 1024


# ---------------------------------------------------------
# Load dataset
# ---------------------------------------------------------

def load_data(path):
    """Load feature vectors and true labels from the CSV."""

    df = pd.read_csv(path)

    feature_cols = sorted(
        [col for col in df.columns if col.startswith("feature_")],
        key=lambda col: int(col.split("_")[1])
    )

    if not feature_cols or "label" not in df.columns:
        raise ValueError(
            "Dataset must contain feature_* columns and a label column."
        )

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()

    if not np.isfinite(X).all() or pd.isna(y).any():
        raise ValueError("Dataset contains missing or invalid values.")

    print(
        f"Loaded {X.shape[0]} observations "
        f"with {X.shape[1]} features"
    )

    return X, y


# ---------------------------------------------------------
# Feature normalization
# ---------------------------------------------------------

def normalize_features(X, method):
    """Apply normalization without using class labels."""

    if method == "none":
        return X.copy()

    elif method == "standard":
        mean = X.mean(axis=0)
        std = X.std(axis=0)

        # Prevent division by zero
        std[std == 0] = 1.0

        return (X - mean) / std

    elif method == "l2":
        norms = np.linalg.norm(X, axis=1, keepdims=True)

        # Prevent division by zero
        norms[norms == 0] = 1.0

        return X / norms

    else:
        raise ValueError(f"Unknown normalization: {method}")


# ---------------------------------------------------------
# Common K-Means evaluation
# ---------------------------------------------------------

def evaluate_kmeans(
    X,
    y,
    k=3,
    init="kmeans++",
    n_init=N_INIT,
    random_state=RANDOM_STATE,
):
    """Train K-Means and calculate evaluation metrics."""

    model = kmeans.KMeans(
        k=k,
        max_iter=MAX_ITER,
        tol=TOL,
        init=init,
        n_init=n_init,
        random_state=random_state,
        batch_size=BATCH_SIZE,
    )

    start = time.perf_counter()

    clusters = model.fit_predict(X)

    elapsed = time.perf_counter() - start

    return {
        "k": k,
        "initialization": init,
        "n_init": n_init,
        "max_iter": MAX_ITER,
        "random_state": random_state,
        "inertia": model.inertia_,
        "ari": adjusted_rand_score(y, clusters),
        "nmi": normalized_mutual_info_score(y, clusters),
        "iterations": model.n_iter_,
        "time_seconds": round(elapsed, 3),
    }


# ---------------------------------------------------------
# Save experiment results
# ---------------------------------------------------------

def save_results(rows, filename):
    """Save experiment results to a CSV file."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / filename

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    print(f"\nSaved results to: {output_path}")

    return df


# ---------------------------------------------------------
# Experiment 1: Number of clusters
# ---------------------------------------------------------

def experiment_1_k_values(X, y):
    """Investigate the effect of changing k."""

    print("\nEXPERIMENT 1: NUMBER OF CLUSTERS\n")

    k_values = [2, 3, 4, 5, 6, 8, 10]

    results = []

    for k in k_values:

        result = evaluate_kmeans(
            X,
            y,
            k=k,
            init="kmeans++",
        )

        result["dataset"] = "sentiment"
        result["normalization"] = "none"

        results.append(result)

        print(
            f"k={k:2d} | "
            f"inertia={result['inertia']:.2f} | "
            f"ARI={result['ari']:.4f} | "
            f"NMI={result['nmi']:.4f} | "
            f"iterations={result['iterations']} | "
            f"time={result['time_seconds']:.2f}s",
            flush=True,
        )

    save_results(
        results,
        "kmeans_01_cluster_counts.csv",
    )


# ---------------------------------------------------------
# Experiment 2: Feature normalization
# ---------------------------------------------------------

def experiment_2_normalization(X, y):
    """Compare different normalization techniques."""

    print("\nEXPERIMENT 2: FEATURE NORMALIZATION\n")

    methods = ["none", "standard", "l2"]

    results = []

    for method in methods:

        X_processed = normalize_features(X, method)

        result = evaluate_kmeans(
            X_processed,
            y,
            k=3,
            init="kmeans++",
        )

        result["dataset"] = "sentiment"
        result["normalization"] = method

        results.append(result)

        print(
            f"normalization={method:8s} | "
            f"inertia={result['inertia']:.2f} | "
            f"ARI={result['ari']:.4f} | "
            f"NMI={result['nmi']:.4f} | "
            f"iterations={result['iterations']} | "
            f"time={result['time_seconds']:.2f}s",
            flush=True,
        )

    save_results(
        results,
        "kmeans_02_normalization.csv",
    )


# ---------------------------------------------------------
# Experiment 3: Initialization methods
# ---------------------------------------------------------

def experiment_3_initialization(X, y):
    """Compare random and k-means++ initialization."""

    print("\nEXPERIMENT 3: INITIALIZATION METHODS\n")

    methods = ["random", "kmeans++"]

    results = []

    for method in methods:

        result = evaluate_kmeans(
            X,
            y,
            k=3,
            init=method,
        )

        result["dataset"] = "sentiment"
        result["normalization"] = "none"

        results.append(result)

        print(
            f"initialization={method:8s} | "
            f"inertia={result['inertia']:.2f} | "
            f"ARI={result['ari']:.4f} | "
            f"NMI={result['nmi']:.4f} | "
            f"iterations={result['iterations']} | "
            f"time={result['time_seconds']:.2f}s",
            flush=True,
        )

    save_results(
        results,
        "kmeans_03_initialization.csv",
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="COMP 472 K-Means clustering experiments"
    )

    parser.add_argument(
        "--experiment",
        choices=["1", "2", "3", "all"],
        default="2",
        help="Choose which clustering experiment to run",
    )

    args = parser.parse_args()

    if not DATA_PATH.is_file():
        parser.error(f"Dataset not found: {DATA_PATH}")

    X, y = load_data(DATA_PATH)

    if args.experiment in ("1", "all"):
        experiment_1_k_values(X, y)

    if args.experiment in ("2", "all"):
        experiment_2_normalization(X, y)

    if args.experiment in ("3", "all"):
        experiment_3_initialization(X, y)

    print("\nExperiment execution completed.")


if __name__ == "__main__":
    main()
