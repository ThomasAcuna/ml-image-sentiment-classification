
"""Save best k-NN validation predictions for team error analysis.

Run from the project root:
    python -m experiments.knn_save_predictions

Outputs:
    results/knn_val_pred_image.npy
    results/knn_val_pred_sentiment.npy
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

from src.data import ROOT, get_split, standardize
from src.knn import predict_multiple


def main():
    output_dir = ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    configurations = {
        "image": {
            "k": 1,
            "metric": "cosine",
            "standardized": True,
            "weighted": False,
        },
        "sentiment": {
            "k": 20,
            "metric": "euclidean",
            "standardized": False,
            "weighted": False,
        },
    }

    for task, config in configurations.items():
        print(f"\nGenerating {task} validation predictions...")

        # Load the team's fixed training/validation split
        X_train, X_val, y_train, y_val = get_split(task)

        # Standardize using training statistics only
        if config["standardized"]:
            X_train, X_val = standardize(X_train, X_val)

        # Run our existing k-NN classifier
        predictions = predict_multiple(
            X_val,
            X_train,
            y_train,
            k=config["k"],
            metric=config["metric"],
            weighted=config["weighted"],
            batch_size=100,
        )

        predictions = np.asarray(predictions, dtype=np.int64)

        # Confirm one prediction per validation example
        assert predictions.shape == y_val.shape

        # Confirm predictions are valid class labels
        n_classes = 50 if task == "image" else 3
        assert np.all((predictions >= 0) & (predictions < n_classes))

        accuracy = accuracy_score(y_val, predictions)

        output_path = output_dir / f"knn_val_pred_{task}.npy"
        np.save(output_path, predictions)

        print(f"Validation accuracy: {accuracy:.4%}")
        print(f"Predictions saved: {len(predictions)}")
        print(f"Saved to: {output_path}")

    print("\nBoth k-NN validation prediction files generated successfully.")


if __name__ == "__main__":
    main()

