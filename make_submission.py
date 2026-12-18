"""
Build the Kaggle submission file from one prediction file per task.

    python make_submission.py \
        --image results/rf_test_pred_image.csv \
        --sentiment results/rf_test_pred_sentiment.csv \
        --out submissions/submission_rf.csv

Each input file must have the columns id,label (one row per test sample of that
task). The output follows the row order of data/sample_submission.csv, which
is NOT the order of the test files, so rows are matched by id.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data import DATA_DIR, ROOT

TASKS = {  # task -> (id prefix, number of test rows, number of classes)
    "image": ("img_", 5000, 50),
    "sentiment": ("text_", 5000, 3),
}


def load_predictions(path, task):
    """Read one task's predictions and check them."""
    prefix, n_rows, n_classes = TASKS[task]
    df = pd.read_csv(path)
    if list(df.columns) != ["id", "label"]:
        raise SystemExit(f"{path}: columns must be id,label, got {list(df.columns)}")
    if len(df) != n_rows:
        raise SystemExit(f"{path}: expected {n_rows} rows, got {len(df)}")
    if not df["id"].str.startswith(prefix).all():
        raise SystemExit(f"{path}: every id must start with {prefix!r} for the {task} task")
    if not df["label"].between(0, n_classes - 1).all():
        raise SystemExit(f"{path}: labels must be between 0 and {n_classes - 1}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="CSV with image test predictions (id,label)")
    parser.add_argument("--sentiment", required=True, help="CSV with sentiment test predictions (id,label)")
    parser.add_argument("--out", required=True, help="where to write the submission CSV")
    args = parser.parse_args()

    image = load_predictions(args.image, "image")
    sentiment = load_predictions(args.sentiment, "sentiment")
    predictions = pd.concat([image, sentiment], ignore_index=True)

    # Follow the sample submission's order, matching every row by its id
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    submission = sample[["id"]].merge(predictions, on="id", how="left", validate="one_to_one")

    if len(submission) != len(sample):
        raise SystemExit("row count changed while merging")
    if submission["label"].isna().any():
        missing = submission.loc[submission["label"].isna(), "id"].head().tolist()
        raise SystemExit(f"some sample ids have no prediction, e.g. {missing}")
    submission["label"] = submission["label"].astype(int)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out, index=False)
    print(f"Wrote {len(submission)} rows to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    print(f"  image rows: {submission['id'].str.startswith('img_').sum()}, "
          f"sentiment rows: {submission['id'].str.startswith('text_').sum()}")


if __name__ == "__main__":
    main()
