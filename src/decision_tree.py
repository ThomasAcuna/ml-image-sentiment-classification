"""
Decision Tree classifier, written from scratch with NumPy.

Used on its own (Decision Tree task) and as the building block of
src/random_forest.py.

    tree = DecisionTree(max_depth=10, criterion="gini")
    tree.fit(X_train, y_train)
    y_pred = tree.predict(X_val)
"""

import numpy as np

# ---------------------------------------------------------------------------
# Impurity: how mixed are the labels in a node? (0 = pure, one class only)
# Both functions take CLASS COUNTS, not labels, e.g. [3, 1] = 3 of class 0,
# 1 of class 1. They also work on a whole table of counts at once (one row
# per candidate node), which the split search in step 4 relies on.
# ---------------------------------------------------------------------------

def gini(counts):
    """Gini impurity = 1 - sum(p^2)."""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1)            # proportions (avoid / 0)
    return 1.0 - (p ** 2).sum(axis=-1)


def entropy(counts):
    """Entropy = -sum(p * log2(p)), with 0 * log2(0) treated as 0."""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return 0.0 - (p * logp).sum(axis=-1)


IMPURITY = {"gini": gini, "entropy": entropy}

class Node:
    """One node of the tree.

    Internal node: asks "is X[:, feature] <= threshold?"
        yes -> left child, no -> right child
    Leaf: feature is None, and `value` holds the class proportions
    of the training samples that reached it.
    """

    def __init__(self, value, feature=None, threshold=None, left=None, right=None):
        self.value = value          # class proportions, shape (n_classes,)
        self.feature = feature      # index of the feature this node tests
        self.threshold = threshold  # go left if X[:, feature] <= threshold
        self.left = left            # child Node for "yes"
        self.right = right          # child Node for "no"

    def is_leaf(self):
        return self.feature is None


class DecisionTree:
    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=None, n_bins=32, seed=None):
        if criterion not in ("gini", "entropy"):
            raise ValueError(f"criterion must be 'gini' or 'entropy', got {criterion!r}")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_bins = n_bins
        self.seed = seed

        # Set by fit() (the trailing _ means "learned from data")
        self.root_ = None
        self.n_classes_ = None

    def fit(self, X, y, n_classes=None):
        """Learn the tree from training data.

        n_classes: total number of classes. Pass it when y might not contain
        every class (e.g. a Random Forest bootstrap sample), so that
        predict_proba always returns one column per class.
        """
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(n_classes) if n_classes is not None else int(y.max()) + 1
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.seed)        # random generator for max_features
        self._n_try = self._n_split_features(self.n_features_)
        self.depth_ = 0          # deepest level reached (for the analysis)
        self.n_leaves_ = 0       # number of leaves (for the analysis)

        X_binned = self._make_bins(X)
        self.root_ = self._build(X, X_binned, y, np.arange(len(y)), depth=0)
        return self

    def _build(self, X, X_binned, y, idx, depth):
        """Recursively build the subtree for the samples `idx`.
        Returns the Node at the top of that subtree."""
        n = len(idx)
        counts = np.bincount(y[idx], minlength=self.n_classes_)
        node = Node(value=counts / n)             # class proportions in this node
        self.depth_ = max(self.depth_, depth)

        stop = ((self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split
                or n < 2 * self.min_samples_leaf
                or counts.max() == n)             # pure: only one class left

        if not stop:
            # features this node may use (all, or a random subset for the forest)
            if self._n_try == self.n_features_:
                features = np.arange(self.n_features_)
            else:
                features = self._rng.choice(self.n_features_, size=self._n_try, replace=False)

            split = self._best_split(X_binned, y, idx, features)
            if split is not None and split[2] > 1e-12:    # a split that actually helps
                feature, threshold, _ = split
                go_left = X[idx, feature] <= threshold
                node.feature = feature
                node.threshold = threshold
                node.left = self._build(X, X_binned, y, idx[go_left], depth + 1)
                node.right = self._build(X, X_binned, y, idx[~go_left], depth + 1)
                return node

        self.n_leaves_ += 1                       # no split: this node is a leaf
        return node

    def predict_proba(self, X):
        """Class proportions of the leaf each row of X lands in.
        Returns an array of shape (n_samples, n_classes)."""
        if self.root_ is None:
            raise RuntimeError("call fit() before predict()")
        X = np.asarray(X)
        out = np.empty((len(X), self.n_classes_))

        # route groups of rows down the tree instead of one row at a time
        stack = [(self.root_, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            if node.is_leaf():
                out[rows] = node.value                  # every row here gets this leaf's proportions
                continue
            go_left = X[rows, node.feature] <= node.threshold
            stack.append((node.left, rows[go_left]))
            stack.append((node.right, rows[~go_left]))
        return out

    def predict(self, X):
        """Most likely class for each row of X."""
        return self.predict_proba(X).argmax(axis=1)
    # ------------------------------------------------------------------
    # Step 4: finding the best split
    # ------------------------------------------------------------------

    def _make_bins(self, X):
        """Choose candidate thresholds for each feature and replace every
        value by its bin number. Done once per fit().

        For each feature the thresholds are its lowest value plus quantiles
        of the remaining values (works well for sparse features that are
        mostly 0). Bin numbers satisfy:  X[i, f] <= edges[f, t]  <=>  bin <= t.

        Sets self.edges_ (n_features, n_bins - 1), padded with +inf.
        Returns X_binned, same shape as X, small integers (uint8).
        """
        if not 2 <= self.n_bins <= 256:
            raise ValueError("n_bins must be between 2 and 256")
        n_features = X.shape[1]
        levels = np.linspace(0, 1, self.n_bins)[1:-1]     # e.g. 30 levels between 0 and 1
        edges = np.full((n_features, self.n_bins - 1), np.inf)
        X_binned = np.empty(X.shape, dtype=np.uint8)

        for f in range(n_features):
            col = X[:, f]
            lowest = col.min()
            rest = col[col > lowest]
            e = [lowest]
            if len(rest) > 0:
                e = np.concatenate([[lowest], np.quantile(rest, levels)])
            e = np.unique(e)                                # sorted, no duplicates
            edges[f, :len(e)] = e
            X_binned[:, f] = np.searchsorted(e, col, side="left")

        self.edges_ = edges
        return X_binned

    def _best_split(self, X_binned, y, idx, features):
        """Best split of the samples `idx` using only the given `features`.

        Returns (feature, threshold, gain), or None if no split is allowed
        (e.g. every split would leave fewer than min_samples_leaf on a side).
        """
        n = len(idx)
        C = self.n_classes_
        B = self.n_bins
        F = len(features)

        # 1. bin number of every (sample, feature) in this node
        codes = X_binned[np.ix_(idx, features)].astype(np.int64)    # shape (n, F)

        # 2. count samples per (feature, bin, class) with ONE bincount:
        #    give every combination its own number, like a house number
        flat = (np.arange(F)[None, :] * B + codes) * C + y[idx][:, None]
        hist = np.bincount(flat.ravel(), minlength=F * B * C).reshape(F, B, C)

        # 3. threshold t sends bins 0..t left: a running sum over the bins
        #    gives the left class counts for every threshold at once
        left = np.cumsum(hist, axis=1)[:, :-1, :]          # (F, B-1, C)
        total = hist.sum(axis=1, keepdims=True)            # (F, 1, C)
        right = total - left
        n_left = left.sum(axis=2)                          # (F, B-1)
        n_right = n - n_left

        # 4. weighted impurity of the two children, for every split
        impurity = IMPURITY[self.criterion]
        score = (n_left * impurity(left) + n_right * impurity(right)) / n

        # 5. ignore splits that break min_samples_leaf, and padded thresholds
        valid = ((n_left >= self.min_samples_leaf)
                 & (n_right >= self.min_samples_leaf)
                 & np.isfinite(self.edges_[features]))
        if not valid.any():
            return None
        score = np.where(valid, score, np.inf)

        # 6. pick the lowest score
        fi, t = np.unravel_index(np.argmin(score), score.shape)
        gain = impurity(total[fi, 0]) - score[fi, t]
        feature = int(features[fi])
        return feature, float(self.edges_[feature, t]), float(gain)
    def _n_split_features(self, n_features):
        """How many features to try at each split (resolves max_features)."""
        mf = self.max_features
        if mf is None:
            return n_features                            # all features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))      # 500 -> 22
        if mf == "log2":
            return max(1, int(np.log2(n_features)))      # 500 -> 8
        if isinstance(mf, float):
            return max(1, int(mf * n_features))          # 0.3 -> 150
        return min(mf, n_features)                       # a plain number