"""
All neural-network experiments on the fixed validation split.

    python -m experiments.nn_experiments                 # both tasks
    python -m experiments.nn_experiments --task image    # one task
    python -m experiments.nn_experiments --quick         # fewer sweeps (fast test)
    python -m experiments.nn_experiments --only-preprocess
    python -m experiments.nn_experiments --task image --pre sqrt_l2

Writes to results/nn/:
    baseline_<task>.csv            validation accuracy of the baseline network
    curves_<task>.png              learning curves (overfitting evidence)
    preprocess_<task>.csv          standard vs raw vs l2 vs sqrt_l2 inputs
    sweep_<task>.csv               one-hyperparameter-at-a-time results
    sweep_<task>.png               bar charts of the sweeps
    report_<task>.txt              precision / recall / F1 per class
    confusion_<task>.png           confusion matrix
    top_confusions_image.csv       most-confused image class pairs
    ../nn_val_pred_<task>.npy      validation predictions (for team error analysis)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data import ROOT, get_split, preprocess
from src.nn import train_model, predict

OUT = ROOT / "results" / "nn"
N_CLASSES = {"image": 50, "sentiment": 3}
SENT_NAMES = ["Negative", "Neutral", "Positive"]

BASELINE = dict(hidden=(256, 64), dropout=0.3, activation="relu",
                lr=1e-3, weight_decay=1e-4, batch_size=128, optimizer="adam")

# Each entry changes ONE setting from BASELINE.
SWEEPS = {
    "hidden": [(), (256,), (256, 64), (512, 256), (1024, 512, 256)],
    "lr": [1e-2, 1e-3, 1e-4],
    "dropout": [0.0, 0.3, 0.5],
    "weight_decay": [0.0, 1e-4, 1e-3],
    "batch_size": [32, 128, 512],
    "activation": ["relu", "tanh", "gelu"],
    "optimizer": ["adam", "sgd"],
}
QUICK_SWEEPS = {"hidden": [(), (256, 64)], "lr": [1e-2, 1e-3]}


def load(task, pre="standard"):
    X_tr, X_val, y_tr, y_val = get_split(task)
    X_tr, X_val = preprocess(pre, X_tr, X_val)
    return X_tr, X_val, y_tr, y_val


def run_preprocessing(task, sweeps_cfg=None):
    """Compare input preprocessing with the baseline network."""
    options = ["standard", "raw", "l2"] + (["sqrt_l2"] if task == "image" else [])
    X_tr_raw, X_val_raw, y_tr, y_val = get_split(task)
    rows = []
    for pre in options:
        X_tr, X_val = preprocess(pre, X_tr_raw, X_val_raw)
        model, hist = train_model(X_tr, y_tr, X_val, y_val, N_CLASSES[task], **BASELINE)
        tr = accuracy_score(y_tr, predict(model, X_tr))
        va = accuracy_score(y_val, predict(model, X_val))
        rows.append({"preprocess": pre, "train_acc": round(tr, 4), "val_acc": round(va, 4),
                     "gap": round(tr - va, 4), "best_epoch": hist["best_epoch"]})
        print(f"  preprocess = {pre:<9} train {tr:.4f}  val {va:.4f}")
    pd.DataFrame(rows).to_csv(OUT / f"preprocess_{task}.csv", index=False)


def plot_curves(hist, task):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(hist["train_loss"], label="train")
    a1.plot(hist["val_loss"], label="validation")
    a1.axvline(hist["best_epoch"] - 1, ls="--", c="gray", label="best epoch")
    a1.set_title(f"{task}: loss"); a1.set_xlabel("epoch"); a1.legend()
    a2.plot(hist["train_acc"], label="train")
    a2.plot(hist["val_acc"], label="validation")
    a2.axvline(hist["best_epoch"] - 1, ls="--", c="gray")
    a2.set_title(f"{task}: accuracy"); a2.set_xlabel("epoch"); a2.legend()
    fig.tight_layout(); fig.savefig(OUT / f"curves_{task}.png", dpi=120); plt.close(fig)


def run_baseline(task, X_tr, X_val, y_tr, y_val):
    print(f"\n=== {task}: baseline {BASELINE}")
    model, hist = train_model(X_tr, y_tr, X_val, y_val, N_CLASSES[task], verbose=True, **BASELINE)
    y_pred = predict(model, X_val)
    acc = accuracy_score(y_val, y_pred)
    train_acc = accuracy_score(y_tr, predict(model, X_tr))
    print(f"--> train acc {train_acc:.4f} | val acc {acc:.4f} | best epoch {hist['best_epoch']} "
          f"| {hist['train_seconds']:.0f}s")
    pd.DataFrame([{"task": task, "train_acc": train_acc, "val_acc": acc,
                   "best_epoch": hist["best_epoch"], "seconds": hist["train_seconds"]}]
                 ).to_csv(OUT / f"baseline_{task}.csv", index=False)
    plot_curves(hist, task)
    return model, y_pred


def run_sweeps(task, X_tr, X_val, y_tr, y_val, sweeps):
    rows = []
    for param, values in sweeps.items():
        for v in values:
            cfg = {**BASELINE, param: v}
            model, hist = train_model(X_tr, y_tr, X_val, y_val, N_CLASSES[task], **cfg)
            train_acc = accuracy_score(y_tr, predict(model, X_tr))
            val_acc = accuracy_score(y_val, predict(model, X_val))
            rows.append({"param": param, "value": str(v), "train_acc": round(train_acc, 4),
                         "val_acc": round(val_acc, 4), "gap": round(train_acc - val_acc, 4),
                         "best_epoch": hist["best_epoch"],
                         "seconds": round(hist["train_seconds"], 1)})
            print(f"  {param:>12} = {str(v):<18} train {train_acc:.4f}  val {val_acc:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"sweep_{task}.csv", index=False)

    params = df["param"].unique()
    fig, axes = plt.subplots(1, len(params), figsize=(3.2 * len(params), 3.5), squeeze=False)
    for ax, p in zip(axes[0], params):
        sub = df[df["param"] == p]
        x = np.arange(len(sub))
        ax.bar(x - 0.2, sub["train_acc"], 0.4, label="train")
        ax.bar(x + 0.2, sub["val_acc"], 0.4, label="val")
        ax.set_xticks(x); ax.set_xticklabels(sub["value"], rotation=45, ha="right", fontsize=8)
        ax.set_title(p); ax.set_ylim(max(0, df["val_acc"].min() - 0.1), 1.0)
    axes[0][0].legend()
    fig.suptitle(f"{task}: one-at-a-time hyperparameter sweeps")
    fig.tight_layout(); fig.savefig(OUT / f"sweep_{task}.png", dpi=120); plt.close(fig)
    return df


def error_analysis(task, y_val, y_pred):
    names = SENT_NAMES if task == "sentiment" else None
    report = classification_report(y_val, y_pred, target_names=names, digits=3)
    (OUT / f"report_{task}.txt").write_text(report)
    print(report)

    cm = confusion_matrix(y_val, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4) if task == "sentiment" else (10, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{task}: confusion matrix")
    if task == "sentiment":
        ax.set_xticks(range(3)); ax.set_xticklabels(SENT_NAMES)
        ax.set_yticks(range(3)); ax.set_yticklabels(SENT_NAMES)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(OUT / f"confusion_{task}.png", dpi=120); plt.close(fig)

    if task == "image":
        off = cm.copy(); np.fill_diagonal(off, 0)
        pairs = sorted(((off[i, j], i, j) for i in range(50) for j in range(50)), reverse=True)[:15]
        df = pd.DataFrame(pairs, columns=["count", "true_class", "predicted_class"])
        df.to_csv(OUT / "top_confusions_image.csv", index=False)
        print("Most confused image classes:\n", df.head(10).to_string(index=False))

    np.save(ROOT / "results" / f"nn_val_pred_{task}.npy", y_pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["image", "sentiment", "both"], default="both")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pre", default="standard",
                    help="preprocessing for baseline+sweeps: standard | raw | l2 | sqrt_l2")
    ap.add_argument("--only-preprocess", action="store_true",
                    help="only run the preprocessing comparison")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    tasks = ["image", "sentiment"] if args.task == "both" else [args.task]
    for task in tasks:
        print(f"\n=== {task}: preprocessing comparison")
        run_preprocessing(task)
        if args.only_preprocess:
            continue
        X_tr, X_val, y_tr, y_val = load(task, args.pre)
        _, y_pred = run_baseline(task, X_tr, X_val, y_tr, y_val)
        error_analysis(task, y_val, y_pred)
        print(f"\n=== {task}: sweeps")
        run_sweeps(task, X_tr, X_val, y_tr, y_val, QUICK_SWEEPS if args.quick else SWEEPS)
    print(f"\nDone. Results in {OUT}")


if __name__ == "__main__":
    main()