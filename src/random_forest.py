"""
Random Forest classifier, written from scratch with NumPy.

Builds many DecisionTrees (src/decision_tree.py), each on a bootstrap sample of
the training data and with a random subset of features tried at every split,
then combines their predictions by voting.

    forest = RandomForest(n_trees=100, max_features="sqrt", seed=42)
    forest.fit(X_train, y_train)
    y_pred = forest.predict(X_val)
"""


import time

import numpy as np

from src.decision_tree import DecisionTree


class RandomForest:
    def __init__(self, n_trees=100, max_features="sqrt", bootstrap=True, voting="soft",
                 oob_score=False, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, n_bins=32, seed=None):
        if n_trees < 1:
            raise ValueError("n_trees must be at least 1")
        if voting not in ("soft", "hard"):
            raise ValueError(f"voting must be 'soft' or 'hard', got {voting!r}")
        if oob_score and not bootstrap:
            raise ValueError("oob_score needs bootstrap=True (otherwise there are no out-of-bag samples)")
        self.n_trees = n_trees
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.voting = voting
        self.oob_score = oob_score
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.seed = seed

        # Set by fit()
        self.trees_ = []          # the trained DecisionTree objects
        self.n_classes_ = None
        self.oob_score_ = None    # out-of-bag accuracy, if oob_score=True

    def fit(self, X, y, n_classes=None, verbose=False):
        """Train n_trees trees, each on its own bootstrap sample.

        verbose=True prints progress every 10 trees.
        If oob_score=True, also sets self.oob_score_: the accuracy on the
        training rows, using for each row only the trees that did not see it.
        """
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.int64)
        n = len(y)
        self.n_classes_ = int(n_classes) if n_classes is not None else int(y.max()) + 1
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        start = time.time()

        if self.oob_score:                                   # OOB: running totals per row
            oob_total = np.zeros((n, self.n_classes_))
            oob_seen = np.zeros(n, dtype=bool)               # has any tree left this row out?

        for i in range(self.n_trees):
            # 1. which training rows this tree sees
            if self.bootstrap:
                sample = rng.integers(0, n, size=n)      # n picks WITH replacement
            else:
                sample = np.arange(n)                    # every row exactly once

            # 2. a tree with the forest's settings and its own seed
            tree = DecisionTree(criterion=self.criterion, max_depth=self.max_depth,
                                min_samples_split=self.min_samples_split,
                                min_samples_leaf=self.min_samples_leaf,
                                max_features=self.max_features, n_bins=self.n_bins,
                                seed=int(rng.integers(2**31)))

            # 3. train it; n_classes keeps all trees' outputs the same width
            tree.fit(X[sample], y[sample], n_classes=self.n_classes_)
            self.trees_.append(tree)

            if self.oob_score:                               # OOB: rows this tree never saw
                out_of_bag = np.ones(n, dtype=bool)
                out_of_bag[sample] = False
                rows = np.flatnonzero(out_of_bag)
                if self.voting == "soft":
                    oob_total[rows] += tree.predict_proba(X[rows])
                else:
                    oob_total[rows, tree.predict(X[rows])] += 1
                oob_seen[rows] = True

            if verbose and ((i + 1) % 10 == 0 or i + 1 == self.n_trees):
                print(f"  {i + 1}/{self.n_trees} trees ({time.time() - start:.0f}s)")

        if self.oob_score:                                   # OOB: final accuracy
            pred = oob_total[oob_seen].argmax(axis=1)
            self.oob_score_ = float(np.mean(pred == y[oob_seen]))
        return self

    def predict_proba(self, X, n_trees=None):
        """Combined class probabilities, shape (n_samples, n_classes).

        voting="soft": average of the trees' class proportions.
        voting="hard": share of trees that voted for each class.
        n_trees: use only the first n_trees trees (None = all). Lets the
        experiments score 10, 50, 100 trees from ONE trained forest.
        """
        if not self.trees_:
            raise RuntimeError("call fit() before predict()")
        X = np.asarray(X)
        trees = self.trees_[:n_trees]
        total = np.zeros((len(X), self.n_classes_))

        for tree in trees:
            if self.voting == "soft":
                total += tree.predict_proba(X)              # add this tree's proportions
            else:
                votes = tree.predict(X)                     # this tree's single best class per row
                total[np.arange(len(X)), votes] += 1        # one vote per row
        return total / len(trees)

    def predict(self, X, n_trees=None):
        """Most likely class for each row of X."""
        return self.predict_proba(X, n_trees).argmax(axis=1)