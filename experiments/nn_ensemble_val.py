"""
How much does averaging several seeds help? Uses the FINAL settings from
experiments/nn_final.py, trains them on the train split, scores on validation.

    python -m experiments.nn_ensemble_val --task image --seeds 5

Prints single-network accuracy for each seed and the accuracy of their average,
then how well the averaged NN blends with kNN (src/knn_proba.py).
Writes results/nn/ensemble_<task>.csv and results/nn/blend_<task>.csv (good for
the report), and the validation predictions used in the team comparison:
    results/nn_val_pred_<task>.npy       the averaged NN alone
    results/nn_knn_val_pred_<task>.npy   NN + kNN blend with nn_final's KNN_WEIGHT
"""
import argparse

import pandas as pd
from sklearn.metrics import accuracy_score

from experiments.nn_final import EPOCHS, FINAL, KNN_WEIGHT, N_CLASSES, PREPROCESS
from src.data import ROOT, get_split, preprocess
import numpy as np

from src.knn_proba import knn_proba
from src.nn import predict_proba, train_model

OUT = ROOT / "results" / "nn"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["image", "sentiment"], default="image")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--reuse-nn", action="store_true",
                    help="reuse NN validation probabilities saved by the last run")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X_tr, X_val, y_tr, y_val = get_split(args.task)
    pk = knn_proba(X_tr, y_tr, X_val, N_CLASSES[args.task])
    print(f"kNN alone: {accuracy_score(y_val, pk.argmax(1)):.4f}")
    X_tr, X_val = preprocess(PREPROCESS[args.task], X_tr, X_val)

    proba_file = OUT / f"nn_val_proba_{args.task}.npy"
    rows, probs = [], 0
    for s in range(0 if args.reuse_nn else args.seeds):
        # fixed epochs, no early stopping: exactly what nn_final does
        model, _ = train_model(X_tr, y_tr, None, None, N_CLASSES[args.task],
                               epochs=EPOCHS[args.task], patience=None, seed=42 + s,
                               **FINAL[args.task])
        p = predict_proba(model, X_val)
        probs = probs + p
        single = accuracy_score(y_val, p.argmax(1))
        ens = accuracy_score(y_val, probs.argmax(1))
        rows.append({"n_seeds": s + 1, "single_acc": round(single, 4), "ensemble_acc": round(ens, 4)})
        print(f"seed {s + 1}: single {single:.4f}   average of {s + 1}: {ens:.4f}")

    if args.reuse_nn:
        probs = np.load(proba_file)
    else:
        pd.DataFrame(rows).to_csv(OUT / f"ensemble_{args.task}.csv", index=False)
        probs = probs / args.seeds
        np.save(proba_file, probs)

    # validation predictions for the team comparison (same order as get_split)
    np.save(ROOT / "results" / f"nn_val_pred_{args.task}.npy", probs.argmax(1))
    print(f"\nNN alone (average of seeds): {accuracy_score(y_val, probs.argmax(1)):.4f}")
    wk_final = KNN_WEIGHT[args.task]
    if wk_final > 0:
        p = wk_final * pk + (1 - wk_final) * probs
        np.save(ROOT / "results" / f"nn_knn_val_pred_{args.task}.npy", p.argmax(1))
        print(f"NN + kNN blend (kNN weight {wk_final}): {accuracy_score(y_val, p.argmax(1)):.4f}")

    # blend: which kNN weight is best? (-> KNN_WEIGHT in nn_final)
    blend = []
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    for wk in grid:
        p = wk * pk + (1 - wk) * probs
        blend.append({"knn_weight": wk, "val_acc": round(accuracy_score(y_val, p.argmax(1)), 4)})
    blend = pd.DataFrame(blend).sort_values("val_acc", ascending=False)
    blend.to_csv(OUT / f"blend_{args.task}.csv", index=False)
    print("\nBEST BLENDS (rest of the weight goes to the NN):")
    print(blend.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
