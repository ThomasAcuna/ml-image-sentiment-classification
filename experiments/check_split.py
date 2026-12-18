"""
Sanity checks for the fixed split. Run with:

    python -m experiments.check_split

Expected: image 16000/4000 (320/80 per class), sentiment 9600/2400 (3200/800 per class).
"""
import numpy as np

from src.data import get_split, get_split_indices, load_task

EXPECTED = {
    "image": {"n_classes": 50, "train": 16000, "val": 4000},
    "sentiment": {"n_classes": 3, "train": 9600, "val": 2400},
}


def check(task):
    exp = EXPECTED[task]
    print(f"\n===== {task.upper()} =====")
    ok = True

    train_idx, val_idx = get_split_indices(task)
    _, y_all, _ = load_task(task)

    # 1. sizes
    print(f"train: {len(train_idx)}  val: {len(val_idx)}")
    if len(train_idx) != exp["train"] or len(val_idx) != exp["val"]:
        print("  FAIL: unexpected sizes"); ok = False

    # 2. no overlap, full coverage, no duplicates
    overlap = np.intersect1d(train_idx, val_idx)
    print(f"overlap between train and val: {len(overlap)}")
    if len(overlap) > 0:
        print("  FAIL: rows appear in both sets"); ok = False
    all_idx = np.concatenate([train_idx, val_idx])
    if len(np.unique(all_idx)) != len(y_all) or len(all_idx) != len(y_all):
        print("  FAIL: split does not cover every row exactly once"); ok = False

    # 3. class balance (stratification)
    X_tr, X_val, y_tr, y_val = get_split(task)
    tr_counts = np.bincount(y_tr, minlength=exp["n_classes"])
    val_counts = np.bincount(y_val, minlength=exp["n_classes"])
    print(f"train per class: min {tr_counts.min()}  max {tr_counts.max()}")
    print(f"val   per class: min {val_counts.min()}  max {val_counts.max()}")
    if tr_counts.min() != tr_counts.max() or val_counts.min() != val_counts.max():
        print("  FAIL: classes are not evenly split"); ok = False

    # 4. shapes
    print(f"X_train {X_tr.shape}  X_val {X_val.shape}")

    print("PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    results = [check("image"), check("sentiment")]
    print("\nALL CHECKS PASSED" if all(results) else "\nFIX THE FAILURES ABOVE")