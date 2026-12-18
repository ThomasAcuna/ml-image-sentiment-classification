import numpy as np 
from src.data import get_split, standardize

# Calculate Euclidean distance between two feature vectors
def euclidean_distance(x1,x2):

    difference = x1 - x2
    squared = difference **2
    total = np.sum(squared)
    distance = np.sqrt(total)

    return distance

# Find the indices of the k closest training examples
def find_nearest_neighbors(x , X_train, k):
   differences = X_train - x

   squared_distances = np.sum(differences **2, axis=1)
   nearest_indices = np.argpartition(squared_distances, k - 1)[:k]

   return nearest_indices

# Predict the most common class among the k nearest neighbors
def majority_vote(nearest_indices, y_train):
    nearest_labels = y_train[nearest_indices]

    counts = np.bincount(nearest_labels)
    prediction = np.argmax(counts)

    return prediction

# Predict the class of a single example using k-nn
def predict_one(x, X_train, y_train, k):
    nearest_indices = find_nearest_neighbors(x, X_train, k)

    prediction = majority_vote(nearest_indices, y_train)

    return prediction 


# Predict multiple examples using different distances and voting methods
def predict_multiple(X_val, X_train, y_train, k,metric="euclidean", 
                     weighted=False,batch_size=100):

    if not 1 <= k <= len(X_train):
        raise ValueError("k must be between 1 and the training set size")

    if metric not in ("euclidean", "manhattan", "cosine"):
        raise ValueError("Unsupported distance metric")

    predictions = []

    # Precompute values that do not change between batches
    if metric == "euclidean":
        train_squared = np.sum(X_train ** 2, axis=1)

    elif metric == "cosine":
        train_norms = np.linalg.norm(X_train, axis=1)
        train_norms = np.maximum(train_norms, 1e-10)

    for start in range(0, len(X_val), batch_size):
        batch = X_val[start:start + batch_size]

        # Calculate distances based on the selected metric
        if metric == "euclidean":
            batch_squared = np.sum(batch ** 2, axis=1)[:, None]

            distances = (
                batch_squared + train_squared
                - 2 * (batch @ X_train.T)
            )

            distances = np.sqrt(np.maximum(distances, 0))

        elif metric == "manhattan":
            distances = np.empty((len(batch), len(X_train)))

            for i, x in enumerate(batch):
                distances[i] = np.sum(np.abs(X_train - x), axis=1)

        elif metric == "cosine":
            batch_norms = np.linalg.norm(batch, axis=1)
            batch_norms = np.maximum(batch_norms, 1e-10)

            similarity = (batch @ X_train.T) / (
                batch_norms[:, None] * train_norms[None, :]
            )

            distances = 1 - np.clip(similarity, -1, 1)

        # Find the k nearest neighbours for each example
        nearest_indices = np.argpartition(
            distances, k - 1, axis=1
        )[:, :k]

        # Predict each example using the selected voting method
        for i, indices in enumerate(nearest_indices):
            labels = y_train[indices]

            if weighted:
                neighbor_distances = distances[i, indices]

                # Exact matches receive all the voting weight
                zero_mask = neighbor_distances <= 1e-10

                if np.any(zero_mask):
                    labels = labels[zero_mask]
                    weights = np.ones(len(labels))
                else:
                    weights = 1 / neighbor_distances

                votes = np.bincount(labels, weights=weights)

            else:
                votes = np.bincount(labels)

            prediction = np.argmax(votes)
            predictions.append(prediction)

    return np.array(predictions)


# Calculate the classification accuracy of our k-NN predictions
def calculate_accuracy(y_true, y_pred):
    correct_predictions = np.sum(y_true == y_pred)

    total_predictions = len(y_true)

    accuracy = correct_predictions / total_predictions

    return accuracy


# Evaluate k-NN using different hyperparameters
def evaluate_knn(task, k, metric="euclidean",weighted=False, normalize=False,
                 batch_size=100):

    X_train, X_val, y_train, y_val = get_split(task)

    if normalize:
        X_train, X_val = standardize(X_train, X_val)

    predictions = predict_multiple(
        X_val, X_train, y_train, k,
        metric=metric,
        weighted=weighted,
        batch_size=batch_size
    )

    accuracy = calculate_accuracy(y_val, predictions)

    return accuracy


## local testing 
if __name__ == "__main__":
    for task in ["image", "sentiment"]:
        print(f"\nEvaluating {task} dataset...")

        accuracy = evaluate_knn(
            task,
            k=3,
            metric="euclidean",
            weighted=False,
            normalize=False,
            batch_size=100
        )

        print(f"Validation accuracy: {accuracy:.2%}")







