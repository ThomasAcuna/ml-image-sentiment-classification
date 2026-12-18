"""
Final Decision Tree: retrain the best tree of each task on ALL labelled rows
and predict the Kaggle test set.

    python -u -m experiments.dt_final

The settings are the best validation results of experiments/dt_experiments.py
(results/dt/best_<task>.txt). Writes results/dt_test_pred_<task>.csv
(columns id,label), ready for make_submission.py.
"""

import time

import numpy as np
import pandas as pd

from src.data import ROOT, load_task, load_test
from src.decision_tree import DecisionTree

BEST = {
    "image": dict(criterion="gini", max_depth=None, min_samples_split=50, min_samples_leaf=1),  # val 0.1245
    "sentiment": dict(criterion="gini", max_depth=5, min_samples_split=2, min_samples_leaf=1),  # val 0.4988
}


def main():
    for task, params in BEST.items():
        X, y, _ = load_task(task)                  # all labelled rows (train + validation)
        X_test, test_ids = load_test(task)
        print(f"\n===== {task}: final Decision Tree =====")
        print(f"  settings: {params}")
        start = time.time()
        tree = DecisionTree(**params).fit(X, y)
        print(f"  trained on {len(y)} rows in {time.time() - start:.0f}s "
              f"(depth {tree.depth_}, {tree.n_leaves_} leaves)")

        pred = tree.predict(X_test)
        out_file = ROOT / "results" / f"dt_test_pred_{task}.csv"
        pd.DataFrame({"id": test_ids, "label": pred}).to_csv(out_file, index=False)
        counts = np.bincount(pred, minlength=tree.n_classes_)
        print(f"  {len(pred)} test predictions saved to {out_file.relative_to(ROOT)}")
        print(f"  predicted classes: min {counts.min()} / max {counts.max()} per class")


if __name__ == "__main__":
    main()
