"""
Weighted k-nearest-neighbour class probabilities, written from scratch (numpy only).
Used to BLEND with the neural network on the image task.

Why it helps: the image features are sparse (85% zeros). Two samples of the same
class tend to switch on the same features, which cosine similarity on
square-rooted features ("Hellinger") measures well. The NN and kNN make
different mistakes, so averaging their probabilities beats both
(validation: kNN 58.5%, small NN 44%, blend 62%).

    P = knn_proba(X_train, y_train, X_query, n_classes=50)
"""
import numpy as np


def hellinger(X):
    """sqrt of each (non-negative) feature, then scale each row to length 1."""
    X = np.sqrt(np.clip(X, 0, None)).astype(np.float32)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return X / norm


def knn_proba(X_train, y_train, X_query, n_classes, k=50, power=20, chunk=1000):
    """Each of the k most similar training samples votes for its class with
    weight similarity**power (a high power makes the closest neighbours count
    much more). Votes are normalized to probabilities."""
    A, B = hellinger(X_train), hellinger(X_query)
    out = np.zeros((len(B), n_classes), dtype=np.float64)
    for s in range(0, len(B), chunk):           # in chunks to save memory
        S = B[s:s + chunk] @ A.T                # cosine similarities
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        sim = np.take_along_axis(S, idx, axis=1).clip(0, None) ** power
        rows = np.arange(len(idx))[:, None].repeat(k, 1)
        np.add.at(out[s:s + chunk], (rows, y_train[idx]), sim)
    out /= out.sum(1, keepdims=True).clip(1e-12, None)
    return out
