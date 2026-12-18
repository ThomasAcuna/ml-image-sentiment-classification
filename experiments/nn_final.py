"""
Train the FINAL neural networks on ALL training data and predict the Kaggle test set.

    python -m experiments.nn_final
    python -m experiments.nn_final --only sentiment   (keeps saved image predictions)
    python -m experiments.nn_final --reuse-nn         (only re-blends, ~1 minute)

1. Put your best settings (from results/nn/sweep_<task>.csv) in FINAL below.
2. Put the best epoch count in EPOCHS (validation found it; there is no
   validation set here, so we train for a fixed number of epochs).
3. Averages N_SEEDS networks (small ensemble) for a more stable result.

Writes:
    results/nn_test_pred_image.npy, results/nn_test_pred_sentiment.npy
    submissions/submission_nn.csv   (ready to upload to Kaggle)
"""

import argparse

import numpy as np
import pandas as pd

from src.data import DATA_DIR, ROOT, load_task, load_test, preprocess
from src.knn_proba import knn_proba
from src.nn import adjust_priors, train_model, predict_proba

# ---- EDIT THESE after looking at your sweep results ----
FINAL = {
    # round-2 refine search winner (results/nn/tune_image_refine.csv): val 0.4993
    "image": dict(hidden=(4096, 1024), dropout=0.7, input_dropout=0.2, activation="gelu",
                  lr=3e-4, weight_decay=1e-5, batch_size=64, optimizer="adam",
                  batchnorm=True, label_smoothing=0.2),
    # wide + heavy dropout; avg of 3 seeds 0.6721 val vs linear 0.6671
    "sentiment": dict(hidden=(1024,), dropout=0.8, input_dropout=0.3, activation="gelu",
                      lr=3e-4, weight_decay=1e-3, batch_size=128, optimizer="adam",
                      batchnorm=True, label_smoothing=0.1),
}
PREPROCESS = {"image": "standard", "sentiment": "standard"}
EPOCHS = {"image": 100, "sentiment": 60}  # best_epoch: image 94, sentiment ~58, +~5% for 25% more data
N_SEEDS = 10
# correct for a different class mix in the test set (see adjust_priors in src/nn.py)
ADJUST_PRIORS = {"image": False, "sentiment": False}
# final probabilities = KNN_WEIGHT * kNN + (1 - KNN_WEIGHT) * NN
# (src/knn_proba.py); pick the weight with experiments/nn_ensemble_val.py
KNN_WEIGHT = {"image": 0.4, "sentiment": 0.0}
N_CLASSES = {"image": 50, "sentiment": 3}


def final_predictions(task, reuse_nn=False):
    X, y, _ = load_task(task)          # ALL labelled data (train + val)
    X_test, test_ids = load_test(task)
    X_raw, X_test_raw = X, X_test
    X, X_test = preprocess(PREPROCESS[task], X, X_test)
    proba_file = ROOT / "results" / f"nn_test_proba_{task}.npy"
    if reuse_nn:                       # skip training: NN probabilities from last run
        probs = np.load(proba_file)
    else:
        probs = 0
        for seed in range(N_SEEDS):
            model, _ = train_model(X, y, None, None, N_CLASSES[task], epochs=EPOCHS[task],
                                   patience=None, seed=42 + seed, **FINAL[task])
            probs = probs + predict_proba(model, X_test)
            print(f"  {task}: seed {seed + 1}/{N_SEEDS} done")
        probs = probs / N_SEEDS
        np.save(proba_file, probs)
    wk = KNN_WEIGHT[task]
    if wk > 0:   # blend the NN with k-NN probabilities (src/knn_proba.py)
        probs = (1 - wk) * probs + wk * knn_proba(X_raw, y, X_test_raw, N_CLASSES[task])
    if ADJUST_PRIORS[task]:
        probs, prior = adjust_priors(probs)
        print(f"  {task}: estimated test class mix {prior.round(3)}")
    pred = probs.argmax(1)
    np.save(ROOT / "results" / f"nn_test_pred_{task}.npy", pred)
    return pd.DataFrame({"id": test_ids, "label": pred})


def saved_predictions(task):
    """Reuse test predictions from an earlier run (skips retraining this task)."""
    _, test_ids = load_test(task)
    pred = np.load(ROOT / "results" / f"nn_test_pred_{task}.npy")
    return pd.DataFrame({"id": test_ids, "label": pred})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["image", "sentiment"],
                    help="retrain only this task, reuse the other's saved predictions")
    ap.add_argument("--reuse-nn", action="store_true",
                    help="don't retrain the NN, reuse its saved test probabilities (fast)")
    args = ap.parse_args()
    parts = [final_predictions(t, args.reuse_nn) if args.only in (None, t)
             else saved_predictions(t)
             for t in ("image", "sentiment")]
    preds = pd.concat(parts, ignore_index=True)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub = sample[["id"]].merge(preds, on="id", how="left", validate="one_to_one")

    assert len(sub) == 10000, "wrong number of rows"
    assert sub["label"].notna().all(), "missing predictions"
    sub["label"] = sub["label"].astype(int)
    img = sub["id"].str.startswith("img_")
    assert sub.loc[img, "label"].between(0, 49).all()
    assert sub.loc[~img, "label"].between(0, 2).all()

    out = ROOT / "submissions" / "submission_nn.csv"
    out.parent.mkdir(exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"Saved {out}  -> upload this to Kaggle")


if __name__ == "__main__":
    main()