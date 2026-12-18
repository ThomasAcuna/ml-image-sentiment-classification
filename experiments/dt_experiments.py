"""
Decision Tree experiments on the fixed train/validation split.

    python -m experiments.dt_experiments                   # both tasks (~15-20 min)
    python -m experiments.dt_experiments --task sentiment  # one task
    python -m experiments.dt_experiments --quick           # a few settings, fast test

Each sweep changes ONE setting from BASELINE (a fully grown Gini tree), so the
effect of every setting can be explained on its own.

Writes to results/dt/:
    sweep_<task>.csv       every run: setting, train/val accuracy, gap, depth, leaves, time
    depth_<task>.png       train vs validation accuracy as max_depth grows
    sweeps_<task>.png      the other settings as bar charts
    best_<task>.txt        best setting, per-class accuracy, most confused classes
    confusion_<task>.png   confusion matrix of the best tree
and results/dt_val_pred_<task>.npy (validation predictions of the best tree,
same order as the validation set, for comparing models sample by sample).
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")  # save plots to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data import ROOT, get_split
from src.decision_tree import DecisionTree

OUT = ROOT / "results" / "dt"
SENT_NAMES = ["Negative", "Neutral", "Positive"]

# Fully grown tree: the starting point every sweep changes ONE setting of.
BASELINE = dict(criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1)

SWEEPS = {
    "max_depth": [2, 5, 10, 15, 20, 30, None],
    "min_samples_leaf": [1, 5, 10, 20, 50],
    "min_samples_split": [2, 10, 50, 100],
    "criterion": ["gini", "entropy"],
}
QUICK_SWEEPS = {"max_depth": [5, 10, None], "criterion": ["gini", "entropy"]}


def run_one(params, X_tr, y_tr, X_val, y_val):
    """Train one tree with these settings and measure it."""
    start = time.time()
    tree = DecisionTree(**params).fit(X_tr, y_tr)
    seconds = time.time() - start
    train_acc = np.mean(tree.predict(X_tr) == y_tr)
    val_pred = tree.predict(X_val)
    val_acc = np.mean(val_pred == y_val)
    stats = {"train_acc": round(train_acc, 4), "val_acc": round(val_acc, 4),
             "gap": round(train_acc - val_acc, 4), "depth": tree.depth_,
             "leaves": tree.n_leaves_, "seconds": round(seconds, 1)}
    return val_pred, stats


def run_sweeps(task, sweeps):
    """Run every sweep. Returns (table of results, best params, best val predictions)."""
    X_tr, X_val, y_tr, y_val = get_split(task)
    done = {}          # settings already trained -> (val_pred, stats); the baseline
                       # appears in every sweep but is only trained once
    rows = []
    for param, values in sweeps.items():
        for value in values:
            params = {**BASELINE, param: value}
            key = tuple(sorted(params.items()))
            if key not in done:
                done[key] = run_one(params, X_tr, y_tr, X_val, y_val)
            val_pred, stats = done[key]
            rows.append({"param": param, "value": str(value), **stats})
            print(f"  {param:>17} = {str(value):<7}  train {stats['train_acc']:.4f}  "
                  f"val {stats['val_acc']:.4f}  depth {stats['depth']:>3}  "
                  f"leaves {stats['leaves']:>5}  {stats['seconds']:.0f}s")

    df = pd.DataFrame(rows)
    best_key = max(done, key=lambda k: done[k][1]["val_acc"])
    return df, dict(best_key), done[best_key][0], y_val


def plot_depth(df, task):
    """Train vs validation accuracy as max_depth grows: the over/underfitting plot."""
    sub = df[df["param"] == "max_depth"]
    if sub.empty:
        return
    x = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, sub["train_acc"], marker="o", label="train")
    ax.plot(x, sub["val_acc"], marker="o", label="validation")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["value"])
    ax.set_xlabel("max_depth")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Decision Tree ({task}): effect of max_depth")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"depth_{task}.png", dpi=120)
    plt.close(fig)


def plot_sweeps(df, task):
    """Bar charts of train/val accuracy for every other setting."""
    params = [p for p in df["param"].unique() if p != "max_depth"]
    if not params:
        return
    fig, axes = plt.subplots(1, len(params), figsize=(3.5 * len(params), 3.5), squeeze=False)
    for ax, p in zip(axes[0], params):
        sub = df[df["param"] == p]
        x = np.arange(len(sub))
        ax.bar(x - 0.2, sub["train_acc"], 0.4, label="train")
        ax.bar(x + 0.2, sub["val_acc"], 0.4, label="validation")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["value"])
        ax.set_title(p)
        ax.set_ylim(0, 1.05)
    axes[0][0].legend()
    fig.suptitle(f"Decision Tree ({task}): one setting changed at a time")
    fig.tight_layout()
    fig.savefig(OUT / f"sweeps_{task}.png", dpi=120)
    plt.close(fig)


def analyse_best(task, best_params, y_val, y_pred):
    """Confusion matrix, per-class accuracy and most confused classes of the best tree."""
    n_classes = 50 if task == "image" else 3
    cm = confusion_matrix(y_val, y_pred, labels=np.arange(n_classes))
    per_class = cm.diagonal() / cm.sum(axis=1)

    lines = [f"Best Decision Tree on {task} (highest validation accuracy)",
             f"settings: {best_params}",
             f"validation accuracy: {np.mean(y_pred == y_val):.4f}", ""]
    if task == "sentiment":
        lines.append("per-class accuracy:")
        lines += [f"  {SENT_NAMES[c]:<9} {per_class[c]:.3f}" for c in range(3)]
    else:
        order = np.argsort(per_class)
        lines.append("5 hardest classes:  " + ", ".join(f"{c} ({per_class[c]:.2f})" for c in order[:5]))
        lines.append("5 easiest classes:  " + ", ".join(f"{c} ({per_class[c]:.2f})" for c in order[-5:][::-1]))
        off = cm.copy()
        np.fill_diagonal(off, 0)
        top = np.argsort(off, axis=None)[::-1][:10]
        lines += ["", "most confused pairs (true -> predicted: count):"]
        lines += [f"  {i} -> {j}: {off[i, j]}" for i, j in zip(*np.unravel_index(top, off.shape))]
    text = "\n".join(lines)
    (OUT / f"best_{task}.txt").write_text(text + "\n")
    print("\n" + text)

    fig, ax = plt.subplots(figsize=(5, 4) if task == "sentiment" else (10, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Decision Tree ({task}): confusion matrix")
    if task == "sentiment":
        ax.set_xticks(range(3))
        ax.set_xticklabels(SENT_NAMES)
        ax.set_yticks(range(3))
        ax.set_yticklabels(SENT_NAMES)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{task}.png", dpi=120)
    plt.close(fig)

    np.save(ROOT / "results" / f"dt_val_pred_{task}.npy", y_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["image", "sentiment", "both"], default="both")
    parser.add_argument("--quick", action="store_true", help="only a few settings (fast test)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    tasks = ["image", "sentiment"] if args.task == "both" else [args.task]
    for task in tasks:
        print(f"\n===== {task}: Decision Tree sweeps =====")
        df, best_params, best_pred, y_val = run_sweeps(task, QUICK_SWEEPS if args.quick else SWEEPS)
        df.to_csv(OUT / f"sweep_{task}.csv", index=False)
        plot_depth(df, task)
        plot_sweeps(df, task)
        analyse_best(task, best_params, y_val, best_pred)
    print(f"\nDone. Results in {OUT}")


if __name__ == "__main__":
    main()