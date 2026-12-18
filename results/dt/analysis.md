# Decision Tree — Analysis

All numbers come from `experiments/dt_experiments.py` on the team's fixed
80/20 stratified validation split (`src/data.py`). Raw results: `sweep_image.csv`,
`sweep_sentiment.csv`; plots: `depth_*.png`, `sweeps_*.png`, `confusion_*.png`.

## 1. Implementation and verification

- Written from scratch with NumPy (`src/decision_tree.py`): recursive tree
  building, split search with Gini or entropy.
- For speed, each feature is reduced to **at most 31 candidate thresholds**
  (its lowest value + 30 quantiles of the remaining values). The lowest value is
  kept separately because the image features are ~85% zeros: one threshold then
  asks "is this feature switched on?", the others split the non-zero values.
- **Verified against scikit-learn's `DecisionTreeClassifier`** on the same split
  (reference only, not part of our solution):

| Configuration | Ours (train / val) | scikit-learn (train / val) |
|---|---|---|
| Image, depth 10 | 0.094 / 0.070 | 0.094 / 0.069 |
| Image, full depth | 1.000 / 0.117 | 1.000 / 0.104 |
| Sentiment, depth 10 | 0.822 / 0.458 | 0.812 / 0.481 |
| Sentiment, full depth | 1.000 / 0.437 | 1.000 / 0.464 |

  Within ~3 points everywhere, neither consistently ahead: the differences come
  from binning (31 thresholds vs every value) and tie-breaking, not from a bug.

## 2. Underfit, overfit or generalize well?

**Sentiment** (`depth_sentiment.png`) shows all three regimes:

| max_depth | Train | Val | Regime |
|---|---|---|---|
| 2 | 0.444 | 0.440 | Underfits: too simple, both low |
| 5 | 0.533 | **0.499** | Generalizes best: highest val, small gap |
| 10 | 0.822 | 0.458 | Overfits |
| None (22) | 1.000 | 0.437 | Overfits: memorizes, val gets worse |

**Image** (`depth_image.png`) never really generalizes:

| max_depth | Train | Val | Leaves | Regime |
|---|---|---|---|---|
| 5 | 0.056 | 0.056 | 22 | Underfits |
| 10 | 0.094 | 0.070 | 133 | Underfits |
| 20 | 0.205 | 0.103 | 753 | Starting to overfit |
| None (106) | 1.000 | 0.117 | 9,017 | Overfits: < 2 samples per leaf |

There is no depth where train and validation are both reasonably high: a
single tree cannot capture this data.

## 3. Effect of each setting

- **`max_depth`** is the strongest control: it decides where the tree moves
  from underfitting to overfitting.
- **`min_samples_leaf` / `min_samples_split`** stop the tree from making tiny
  leaves, which shrinks the train/validation gap.
  - Image: `min_samples_leaf=20` gives **the same accuracy as the full tree**
    (0.123 vs 0.117) with **624 leaves instead of 9,017**, in 6 s instead of
    66 s. A much simpler model loses nothing.
  - Sentiment: `min_samples_leaf=50` gives 0.490, close to the best depth-5
    tree. Limiting leaf size and limiting depth achieve the same thing.
- **`criterion`**: small effect, and in opposite directions. Entropy is lower on
  image (0.102 vs 0.117) and slightly higher on sentiment (0.455 vs 0.437).
  On image, entropy grew a much shallower tree (depth 46 vs 106), consistent
  with entropy favouring more balanced splits.
- **Noise caveat:** with 4,000 image validation samples an accuracy varies by
  about ±0.5 points by chance; with 2,400 sentiment samples, about ±1 point.
  The "best" image setting (`min_samples_split=50`, 0.1245) is not meaningfully
  better than its neighbours; only differences of a few points are real.

**Best settings (highest validation accuracy):**

| Task | Settings | Val accuracy |
|---|---|---|
| Image | gini, max_depth=None, min_samples_split=50 | 0.1245 |
| Sentiment | gini, max_depth=5 | 0.4988 |

## 4. Why a tree struggles, especially on images

- Each question looks at **one feature** ("is feature 454 ≤ 0.19?"). The
  features come from neural networks, which spread information across **many
  features at once**, so no single feature separates the classes well.
- Evidence: the best possible first split on image lowers Gini impurity by only
  **0.005** (from 0.98).
- The sparse image features produce **lopsided trees**: splits like "is this
  feature switched on?" peel off small groups. Only 133 leaves at depth 10,
  out of up to 1,024 possible.
- With 50 classes, each leaf needs many questions to isolate one class, so the
  tree runs out of data before it runs out of classes.
- Sentiment is easier for a tree (3 classes) but still far behind the neural net.

## 5. Difficult examples

- **Sentiment:** **Neutral is the hardest class** (0.300 correct vs Negative
  0.632, Positive 0.564). Neutral text lies *between* the other two, which
  axis-aligned thresholds struggle to cut out.
- **Image:** the hardest classes (9, 29, 17, 31, 35) are almost never right
  (0.01–0.04); the easiest is class 46 (0.55), then 5 (0.44) and 2 (0.34).
- The most confused pairs (2 ↔ 3 ↔ 4, 12 ↔ 25) are **the same ones the neural
  network confuses**. Two very different algorithms making the same mistakes
  suggests these classes are genuinely close in the feature space.

## 6. Comparison and what comes next

| Task | Best Decision Tree | Neural Network |
|---|---|---|
| Image | 0.125 | ~0.50 |
| Sentiment | 0.499 | ~0.67 |

- The tree's main problem is **high variance**: deep trees fit the training set
  perfectly but depend heavily on the exact data they saw.
- A **Random Forest** addresses exactly that: many trees, each trained on a
  random resample and limited to random subsets of features, voting together,
  so their individual errors partly cancel out. The biggest gain is expected on
  images, where a single tree is weakest.

## Suggested slides

1. `depth_sentiment.png`: the clearest underfit / best / overfit picture.
2. `depth_image.png`: overfitting without ever generalizing well.
3. `sweeps_image.png`: same accuracy with a far simpler tree.
4. The scikit-learn verification table (section 1).
5. `confusion_sentiment.png`: Neutral as the hardest class.