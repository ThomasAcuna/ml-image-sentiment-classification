"""
Random search over COMBINATIONS of hyperparameters (the sweeps only changed
one setting at a time). Mainly for the image task, where there is room to gain.

    python -m experiments.nn_tune --task image --trials 40
    python -m experiments.nn_tune --task sentiment --trials 25
    python -m experiments.nn_tune --task image --space refine --trials 30 --epochs 250

Writes results/nn/tune_<task>.csv sorted best-first. The top rows tell you
what to put in FINAL in experiments/nn_final.py.
"""
import argparse
import random

import pandas as pd
from sklearn.metrics import accuracy_score

from src.data import ROOT, get_split, preprocess
from src.nn import train_model, predict

OUT = ROOT / "results" / "nn"
N_CLASSES = {"image": 50, "sentiment": 3}

SPACES = {}
SPACES["wide"] = {
    "hidden": [(), (512,), (1024,), (2048,), (512, 256), (1024, 512), (1024, 256)],
    "dropout": [0.3, 0.5, 0.6, 0.7],
    "input_dropout": [0.0, 0.1, 0.2, 0.3],
    "lr": [3e-4, 1e-3, 2e-3],
    "weight_decay": [1e-4, 1e-3, 1e-2, 5e-2],
    "batch_size": [128, 256, 512],
    "activation": ["relu", "gelu"],
    "optimizer": ["adam", "adamw"],
    "batchnorm": [False, True],
    "label_smoothing": [0.0, 0.1, 0.2],
}
# round 2: zoom in around the round-1 winner (val 0.470):
# (2048,) dropout .7 input_dropout .2 gelu adam lr 3e-4 bs 128 batchnorm ls .1
SPACES["refine"] = {
    "hidden": [(2048,), (4096,), (2048, 1024), (4096, 1024)],
    "dropout": [0.6, 0.7, 0.8],
    "input_dropout": [0.1, 0.2, 0.3, 0.4],
    "lr": [1e-4, 3e-4, 1e-3],
    "weight_decay": [1e-5, 1e-4, 1e-3],
    "batch_size": [64, 128, 256],
    "activation": ["gelu", "relu"],
    "optimizer": ["adam", "adamw"],
    "batchnorm": [True],
    "label_smoothing": [0.1, 0.2],
    "scheduler": ["none", "cosine"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["image", "sentiment"], default="image")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--pre", default="standard")
    ap.add_argument("--space", choices=list(SPACES), default="wide")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0, help="change to get different trials")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X_tr, X_val, y_tr, y_val = get_split(args.task)
    X_tr, X_val = preprocess(args.pre, X_tr, X_val)

    rng = random.Random(args.seed)
    SPACE = SPACES[args.space]
    suffix = "" if args.space == "wide" else f"_{args.space}"
    rows = []
    for t in range(1, args.trials + 1):
        cfg = {k: rng.choice(v) for k, v in SPACE.items()}
        model, hist = train_model(X_tr, y_tr, X_val, y_val, N_CLASSES[args.task],
                                  epochs=args.epochs, patience=20 if args.space == "refine" else 15, **cfg)
        tr = accuracy_score(y_tr, predict(model, X_tr))
        va = accuracy_score(y_val, predict(model, X_val))
        rows.append({**{k: str(v) for k, v in cfg.items()}, "train_acc": round(tr, 4),
                     "val_acc": round(va, 4), "best_epoch": hist["best_epoch"],
                     "seconds": round(hist["train_seconds"], 1)})
        best = max(r["val_acc"] for r in rows)
        print(f"[{t:3d}/{args.trials}] val {va:.4f} (best so far {best:.4f})  {cfg}")
        pd.DataFrame(rows).sort_values("val_acc", ascending=False).to_csv(
            OUT / f"tune_{args.task}{suffix}.csv", index=False)  # saved every trial

    df = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
    print("\nTOP 5:\n", df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()