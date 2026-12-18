"""
Random Forest experiments on the fixed train/validation split.

    python -m experiments.rf_experiments                   # both tasks (~30-40 min)
    python -m experiments.rf_experiments --task sentiment  # one task
    python -m experiments.rf_experiments --quick           # a few settings, fast test

Part 1 - number of trees: ONE forest of max(TREE_COUNTS) trees is trained and
         scored using its first 1, 5, 10, ... trees (much faster than training
         a separate forest for every count).
Part 2 - sweeps: each run changes ONE setting from BASELINE. Every run is scored
         with both soft and hard voting (voting does not change training).
Part 3 - comparison with the best single Decision Tree (results/dt/).
Part 4 - analysis of the best forest (confusion matrix, hard classes).

Writes to results/rf/:
    trees_<task>.csv / .png     accuracy vs number of trees
    sweep_<task>.csv            every sweep run (train/val/OOB accuracy, time, ...)
    sweeps_<task>.png           bar charts of the sweeps
    compare_<task>.png          Decision Tree vs Random Forest
    best_<task>.txt             best setting, per-class accuracy, confused classes
    confusion_<task>.png        confusion matrix of the best forest
and results/rf_val_pred_<task>.npy (validation predictions of the best forest).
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
from src.random_forest import RandomForest

OUT = ROOT / "results" / "rf"
DT_RESULTS = ROOT / "results" / "dt"
SEED = 42
SENT_NAMES = ["Negative", "Neutral", "Positive"]
N_CLASSES = {"image": 50, "sentiment": 3}

# Starting point that every sweep changes ONE setting of.
BASELINE = dict(n_trees=50, max_features="sqrt", bootstrap=True, criterion="gini",
                max_depth=None, min_samples_leaf=1)
SWEEPS = {
    "max_features": ["log2", "sqrt", 0.1, 0.2],     # image: 8, 22, 50, 100 features
    "max_depth": [5, 10, 20, None],
    "min_samples_leaf": [1, 5, 20],
    "bootstrap": [True, False],
    "criterion": ["gini", "entropy"],
}
TREE_COUNTS = [1, 5, 10, 25, 50, 100, 150, 200]

QUICK_BASELINE = {**BASELINE, "n_trees": 10}
QUICK_SWEEPS = {"max_features": ["log2", "sqrt"], "max_depth": [5, None]}
QUICK_TREE_COUNTS = [1, 5, 10, 20]


def accuracy(totals, y):
    """Accuracy of vote totals (rows = samples, columns = classes)."""
    return float(np.mean(totals.argmax(axis=1) == y))


def tree_count_curve(task, X_tr, y_tr, X_val, y_val, base, counts):
    """Part 1: train one big forest, score its first n trees for every n in counts."""
    params = {**base, "n_trees": max(counts)}
    print(f"\n--- number of trees (one forest of {max(counts)} trees)")
    start = time.time()
    forest = RandomForest(**params, oob_score=True, seed=SEED).fit(X_tr, y_tr, verbose=True)
    seconds = time.time() - start

    C = N_CLASSES[task]
    soft_tr = np.zeros((len(X_tr), C))
    soft_val = np.zeros((len(X_val), C))
    rows = []
    for i, tree in enumerate(forest.trees_, start=1):     # add the trees one by one
        soft_tr += tree.predict_proba(X_tr)
        soft_val += tree.predict_proba(X_val)
        if i in counts:
            rows.append({"n_trees": i, "train_acc": round(accuracy(soft_tr, y_tr), 4),
                         "val_acc": round(accuracy(soft_val, y_val), 4)})
            print(f"  first {i:>3} trees: train {rows[-1]['train_acc']:.4f}  "
                  f"val {rows[-1]['val_acc']:.4f}")
    print(f"  OOB accuracy of all {max(counts)} trees: {forest.oob_score_:.4f}  "
          f"(training took {seconds:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"trees_{task}.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["n_trees"], df["train_acc"], marker="o", label="train")
    ax.plot(df["n_trees"], df["val_acc"], marker="o", label="validation")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Random Forest ({task}): effect of the number of trees")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"trees_{task}.png", dpi=120)
    plt.close(fig)

    best = df.loc[df["val_acc"].idxmax()]
    val_pred = soft_val.argmax(axis=1)   # predictions of the full big forest
    return df, {**params}, float(df["val_acc"].iloc[-1]), val_pred, int(best["n_trees"])


def run_one(params, X_tr, y_tr, X_val, y_val, n_classes):
    """Train one forest and score it (soft AND hard voting, OOB)."""
    use_oob = params["bootstrap"]          # without bootstrap there are no out-of-bag samples
    start = time.time()
    forest = RandomForest(**params, oob_score=use_oob, seed=SEED).fit(X_tr, y_tr)
    seconds = time.time() - start

    soft_tr = np.zeros((len(X_tr), n_classes))
    soft_val = np.zeros((len(X_val), n_classes))
    hard_val = np.zeros((len(X_val), n_classes))
    rows_val = np.arange(len(X_val))
    for tree in forest.trees_:
        soft_tr += tree.predict_proba(X_tr)
        p = tree.predict_proba(X_val)
        soft_val += p
        hard_val[rows_val, p.argmax(axis=1)] += 1     # each tree's single vote

    train_acc = accuracy(soft_tr, y_tr)
    val_acc = accuracy(soft_val, y_val)
    stats = {"train_acc": round(train_acc, 4), "val_acc": round(val_acc, 4),
             "val_acc_hard": round(accuracy(hard_val, y_val), 4),
             "oob_acc": round(forest.oob_score_, 4) if use_oob else float("nan"), "gap": round(train_acc - val_acc, 4),
             "avg_depth": round(np.mean([t.depth_ for t in forest.trees_]), 1),
             "avg_leaves": round(np.mean([t.n_leaves_ for t in forest.trees_])),
             "seconds": round(seconds, 1)}
    return soft_val.argmax(axis=1), stats


def run_sweeps(task, X_tr, y_tr, X_val, y_val, base, sweeps):
    """Part 2: every sweep changes one setting; identical settings are trained once."""
    print(f"\n--- sweeps ({base['n_trees']} trees each)")
    done = {}
    rows = []
    for param, values in sweeps.items():
        for value in values:
            params = {**base, param: value}
            key = tuple(sorted((k, str(v)) for k, v in params.items()))
            if key not in done:
                done[key] = (params, *run_one(params, X_tr, y_tr, X_val, y_val, N_CLASSES[task]))
            _, val_pred, stats = done[key]
            rows.append({"param": param, "value": str(value), **stats})
            print(f"  {param:>16} = {str(value):<6} train {stats['train_acc']:.4f}  "
                  f"val {stats['val_acc']:.4f} (hard {stats['val_acc_hard']:.4f})  "
                  f"OOB {stats['oob_acc']:.4f}  depth {stats['avg_depth']:>5}  "
                  f"{stats['seconds']:.0f}s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"sweep_{task}.csv", index=False)
    best_params, best_pred, best_stats = max(done.values(), key=lambda d: d[2]["val_acc"])
    return df, best_params, best_stats["val_acc"], best_pred


def plot_sweeps(df, task):
    params = list(df["param"].unique())
    fig, axes = plt.subplots(1, len(params), figsize=(3.5 * len(params), 3.5), squeeze=False)
    for ax, p in zip(axes[0], params):
        sub = df[df["param"] == p]
        x = np.arange(len(sub))
        ax.bar(x - 0.27, sub["train_acc"], 0.27, label="train")
        ax.bar(x, sub["val_acc"], 0.27, label="validation")
        ax.bar(x + 0.27, sub["oob_acc"], 0.27, label="OOB")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["value"])
        ax.set_title(p)
        ax.set_ylim(0, 1.05)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)   # one legend under all charts
    fig.suptitle(f"Random Forest ({task}): one setting changed at a time")
    fig.tight_layout(rect=(0, 0.08, 1, 1))                     # leave room for the legend
    fig.savefig(OUT / f"sweeps_{task}.png", dpi=120)
    plt.close(fig)


def compare_with_tree(task, trees_df, best_val):
    """Part 3: best single Decision Tree vs a 1-tree forest vs the best forest."""
    dt_file = DT_RESULTS / f"sweep_{task}.csv"
    if not dt_file.exists():
        print("  (no Decision Tree results found, skipping the comparison)")
        return
    dt_best = pd.read_csv(dt_file)["val_acc"].max()
    one_tree = trees_df.loc[trees_df["n_trees"] == trees_df["n_trees"].min(), "val_acc"].iloc[0]
    names = ["best single\nDecision Tree", "1 forest tree", "best\nRandom Forest"]
    values = [dt_best, one_tree, best_val]
    print(f"\n--- comparison: best Decision Tree {dt_best:.4f} | 1 forest tree {one_tree:.4f} "
          f"| best Random Forest {best_val:.4f}")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(names, values, color=["#999999", "#bbbbbb", "#2a7ab9"])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom")
    ax.set_ylabel("validation accuracy")
    ax.set_title(f"{task}: Decision Tree vs Random Forest")
    ax.set_ylim(0, max(values) * 1.2)
    fig.tight_layout()
    fig.savefig(OUT / f"compare_{task}.png", dpi=120)
    plt.close(fig)


def analyse_best(task, best_params, y_val, y_pred):
    """Part 4: confusion matrix, per-class accuracy and most confused classes."""
    n_classes = N_CLASSES[task]
    cm = confusion_matrix(y_val, y_pred, labels=np.arange(n_classes))
    per_class = cm.diagonal() / cm.sum(axis=1)

    lines = [f"Best Random Forest on {task} (highest validation accuracy)",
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
    ax.set_title(f"Random Forest ({task}): confusion matrix")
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

    np.save(ROOT / "results" / f"rf_val_pred_{task}.npy", y_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["image", "sentiment", "both"], default="both")
    parser.add_argument("--quick", action="store_true", help="only a few settings (fast test)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = QUICK_BASELINE if args.quick else BASELINE
    sweeps = QUICK_SWEEPS if args.quick else SWEEPS
    counts = QUICK_TREE_COUNTS if args.quick else TREE_COUNTS

    tasks = ["image", "sentiment"] if args.task == "both" else [args.task]
    for task in tasks:
        print(f"\n===== {task}: Random Forest experiments =====")
        X_tr, X_val, y_tr, y_val = get_split(task)

        trees_df, big_params, big_val, big_pred, _ = tree_count_curve(
            task, X_tr, y_tr, X_val, y_val, base, counts)
        sweep_df, sw_params, sw_val, sw_pred = run_sweeps(
            task, X_tr, y_tr, X_val, y_val, base, sweeps)
        plot_sweeps(sweep_df, task)

        # best forest overall: the big forest from part 1 or the best sweep run
        if big_val >= sw_val:
            best_params, best_val, best_pred = big_params, big_val, big_pred
        else:
            best_params, best_val, best_pred = sw_params, sw_val, sw_pred
        compare_with_tree(task, trees_df, best_val)
        analyse_best(task, best_params, y_val, best_pred)
    print(f"\nDone. Results in {OUT}")


if __name__ == "__main__":
    main()