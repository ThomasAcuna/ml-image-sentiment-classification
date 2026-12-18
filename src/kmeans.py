"""K-Means clustering implemented from scratch with NumPy.

COMP 472 — Fall 2026

This module only uses feature vectors (X) to learn clusters. True class labels
must not be passed to fit(); they can be used later for external evaluation.
"""

import numpy as np


class KMeans:
    """Euclidean k-means clustering with optional k-means++ initialization.

    Parameters
    ----------S
    k : int
        Number of clusters.
    max_iter : int
        Maximum number of centroid-update iterations for each restart.
    tol : float
        Stop when the largest centroid movement is no greater than this value.
    init : str
        Either 'random' (distinct samples) or 'kmeans++'.
    n_init : int
        Number of independent restarts; keep the solution with lowest inertia.
    random_state : int
        Seed for reproducible initialization.
    batch_size : int
        Number of samples processed at once when calculating distances.
    """

    def __init__(
        self,
        k=3,
        max_iter=100,
        tol=1e-4,
        init="kmeans++",
        n_init=5,
        random_state=42,
        batch_size=1024,
    ):
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        if init not in ("random", "kmeans++"):
            raise ValueError("init must be 'random' or 'kmeans++'")
        if not isinstance(n_init, (int, np.integer)) or n_init < 1:
            raise ValueError("n_init must be a positive integer")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        self.k = int(k)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.init = init
        self.n_init = int(n_init)
        self.random_state = random_state
        self.batch_size = int(batch_size)

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite numerical values")
        return X

    def _squared_distances(self, X, centroids):
        """Return squared Euclidean distances: shape (n_samples, k).

        Use ||x-c||^2 = ||x||^2 + ||c||^2 - 2*x@c to avoid allocating
        the much larger (n_samples, k, n_features) difference array.
        """
        d2 = (
            np.sum(X * X, axis=1)[:, None]
            + np.sum(centroids * centroids, axis=1)[None, :]
            - 2.0 * (X @ centroids.T)
        )
        return np.maximum(d2, 0.0)  # protect against round-off

    def _initialize_centroids(self, X, rng):
        n_samples = X.shape[0]
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.k, replace=False)
            return X[indices].copy()

        # k-means++: sample new centroids with probability proportional
        # to squared distance from the nearest previously chosen centroid.
        centroids = np.empty((self.k, X.shape[1]), dtype=np.float64)
        selected = np.zeros(n_samples, dtype=bool)
        first = int(rng.integers(n_samples))
        centroids[0] = X[first]
        selected[first] = True
        closest_d2 = self._squared_distances(X, centroids[:1])[:, 0]

        for j in range(1, self.k):
            probabilities = closest_d2.copy()
            probabilities[selected] = 0.0
            total = probabilities.sum()
            if total <= 0:
                # All points may be identical. Choose an unused index.
                idx = int(rng.choice(np.flatnonzero(~selected)))
            else:
                idx = int(rng.choice(n_samples, p=probabilities / total))
            centroids[j] = X[idx]
            selected[idx] = True
            new_d2 = self._squared_distances(X, centroids[j:j + 1])[:, 0]
            closest_d2 = np.minimum(closest_d2, new_d2)

        return centroids

    def _assign_clusters(self, X, centroids):
        """Find nearest centroid and its squared distance for each sample."""
        labels = np.empty(X.shape[0], dtype=np.int64)
        min_d2 = np.empty(X.shape[0], dtype=np.float64)
        for start in range(0, X.shape[0], self.batch_size):
            stop = min(start + self.batch_size, X.shape[0])
            d2 = self._squared_distances(X[start:stop], centroids)
            nearest = np.argmin(d2, axis=1)
            labels[start:stop] = nearest
            min_d2[start:stop] = d2[np.arange(stop - start), nearest]
        return labels, min_d2

    def fit(self, X):
        """Learn clusters from unlabeled feature vectors X."""
        X = self._check_X(X)
        n_samples, n_features = X.shape
        if self.k > n_samples:
            raise ValueError("k cannot exceed the number of samples")

        master_rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        best_centroids = None
        best_labels = None
        best_n_iter = None

        for _ in range(self.n_init):
            rng = np.random.default_rng(master_rng.integers(0, 2**32))
            centroids = self._initialize_centroids(X, rng)

            for iteration in range(1, self.max_iter + 1):
                labels, min_d2 = self._assign_clusters(X, centroids)
                counts = np.bincount(labels, minlength=self.k)
                updated = np.zeros((self.k, n_features), dtype=np.float64)
                np.add.at(updated, labels, X)

                nonempty = counts > 0
                updated[nonempty] /= counts[nonempty, None]

                if not np.all(nonempty):
                    # Re-seed empty clusters at distant observations.
                    # The next iteration will reassign samples.
                    farthest_first = np.argsort(min_d2)[::-1]
                    used = set()
                    for cluster in np.flatnonzero(~nonempty):
                        for idx in farthest_first:
                            if int(idx) not in used:
                                updated[cluster] = X[idx]
                                used.add(int(idx))
                                break

                movement = np.linalg.norm(updated - centroids, axis=1).max()
                centroids = updated
                if movement <= self.tol:
                    break

            # Recompute labels and inertia with the FINAL centroids.
            labels, min_d2 = self._assign_clusters(X, centroids)
            inertia = float(min_d2.sum())
            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids.copy()
                best_labels = labels.copy()
                best_n_iter = iteration

        self.centroids_ = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        return self

    def predict(self, X):
        """Assign new feature vectors to the nearest learned centroid."""
        if self.centroids_ is None:
            raise RuntimeError("Call fit(X) before predict(X)")
        X = self._check_X(X)
        if X.shape[1] != self.centroids_.shape[1]:
            raise ValueError("X has a different number of features than training data")
        labels, _ = self._assign_clusters(X, self.centroids_)
        return labels

    def fit_predict(self, X):
        """Fit the model and return cluster assignments for X."""
        return self.fit(X).labels_.copy()
