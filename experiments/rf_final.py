"""
Final Random Forest: choose the settings, retrain on ALL training data,
predict the Kaggle test set.

Stage 1 - validate (train split -> validation split, 100 trees each):
    python -u -m experiments.rf_final --stage validate
    The sweeps changed ONE setting at a time. This checks whether the best
    settings still help when COMBINED, and writes
    results/rf/final_candidates_<task>.csv.

Stage 2 - final (all 20,000 / 12,000 labelled rows -> test set):
    python -u -m experiments.rf_final --stage final
    Takes the candidate with the highest validation accuracy from stage 1,
    retrains it with FINAL_TREES trees on ALL labelled training rows, and writes
    results/rf_test_pred_<task>.csv  (columns: id,label - ready to be merged
    into the team's submission file).

Both stages accept --task image|sentiment|both (default both).
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from src.data import ROOT, get_split, load_task, load_test
from src.random_forest import RandomForest

OUT = ROOT / "results" / "rf"
SEED = 42
VALIDATE_TREES = 100
FINAL_TREES = {"image": 300, "sentiment": 200}

# Combinations built from the best single settings in the sweeps
# (see results/rf/analysis.md, section 4). The first one is the plain baseline.
BASE = dict(max_features="sqrt", bootstrap=True, criterion="gini",
            max_depth=None, min_samples_leaf=1)
CANDIDATES = {
    "image": {
        "baseline":                 {**BASE},
        "no-bootstrap, leaf 5":     {**BASE, "bootstrap": False, "min_samples_leaf": 5},
        "no-bootstrap, leaf 5, 0.1": {**BASE, "bootstrap": False, "min_samples_leaf": 5, "max_features": 0.1},
        "no-bootstrap, leaf 5, 0.2": {**BASE, "bootstrap": False, "min_samples_leaf": 5, "max_features": 0.2},
    },
    "sentiment": {
        "baseline":                  {**BASE},
        "0.1, leaf 20":              {**BASE, "max_features": 0.1, "min_samples_leaf": 20},
        "0.1, leaf 20, no-bootstrap": {**BASE, "max_features": 0.1, "min_samples_leaf": 20, "bootstrap": False},
        "0.1, leaf 20, entropy":     {**BASE, "max_features": 0.1, "min_samples_leaf": 20, "criterion": "entropy"},
    },
}


def validate(task):
    """Stage 1: score every candidate on the validation split."""
    X_tr, X_val, y_tr, y_val = get_split(task)
    rows = []
    print(f"\n===== {task}: validating combined settings ({VALIDATE_TREES} trees each) =====")
    for name, params in CANDIDATES[task].items():
        start = time.time()
        forest = RandomForest(n_trees=VALIDATE_TREES, seed=SEED, **params).fit(X_tr, y_tr)
        seconds = time.time() - start
        val_acc = float(np.mean(forest.predict(X_val) == y_val))
        rows.append({"name": name, "val_acc": round(val_acc, 4), "seconds": round(seconds),
                     "params": json.dumps(params)})
        print(f"  {name:<28} val {val_acc:.4f}   ({seconds:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"final_candidates_{task}.csv", index=False)
    best = df.loc[df["val_acc"].idxmax()]
    print(f"  -> best: {best['name']} ({best['val_acc']:.4f})")


def final(task):
    """Stage 2: retrain the best candidate on ALL labelled rows, predict the test set."""
    cand_file = OUT / f"final_candidates_{task}.csv"
    if not cand_file.exists():
        raise SystemExit(f"{cand_file} not found - run --stage validate first")
    df = pd.read_csv(cand_file)
    best = df.loc[df["val_acc"].idxmax()]
    params = json.loads(best["params"])
    n_trees = FINAL_TREES[task]

    X, y, _ = load_task(task)                # all labelled rows (train + validation)
    X_test, test_ids = load_test(task)
    print(f"\n===== {task}: final forest =====")
    print(f"  settings: {best['name']} {params}, {n_trees} trees")
    print(f"  training on all {len(y)} labelled rows (validation accuracy was {best['val_acc']:.4f})")

    start = time.time()
    forest = RandomForest(n_trees=n_trees, seed=SEED, oob_score=params["bootstrap"], **params)
    forest.fit(X, y, verbose=True)
    print(f"  trained in {time.time() - start:.0f}s")
    if forest.oob_score_ is not None:
        print(f"  OOB accuracy (no validation set any more): {forest.oob_score_:.4f}")

    pred = forest.predict(X_test)
    out_file = ROOT / "results" / f"rf_test_pred_{task}.csv"
    pd.DataFrame({"id": test_ids, "label": pred}).to_csv(out_file, index=False)
    counts = np.bincount(pred, minlength=forest.n_classes_)
    print(f"  {len(pred)} test predictions saved to {out_file.relative_to(ROOT)}")
    print(f"  predicted classes: min {counts.min()} / max {counts.max()} per class")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validate", "final"], required=True)
    parser.add_argument("--task", choices=["image", "sentiment", "both"], default="both")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    tasks = ["image", "sentiment"] if args.task == "both" else [args.task]
    for task in tasks:
        if args.stage == "validate":
            validate(task)
        else:
            final(task)


if __name__ == "__main__":
    main()