# Random Forest — Analysis

All numbers come from `experiments/rf_experiments.py` on the team's fixed
80/20 stratified validation split (`src/data.py`). Full output: `run_log.txt`.
Raw results: `trees_*.csv`, `sweep_*.csv`; plots: `trees_*.png`, `sweeps_*.png`,
`compare_*.png`, `confusion_*.png`.

## 1. Implementation and verification

- Written from scratch (`src/random_forest.py`) on top of our own
  `DecisionTree`: each tree trains on a **bootstrap sample** (n rows drawn with
  replacement) and tries a **random subset of features** at every split
  (`max_features`). Predictions are combined by **soft voting** (average of the
  trees' class proportions) or **hard voting** (one vote per tree).
- **Out-of-bag (OOB) score**: every training row is predicted only by the trees
  that did not see it (~37% of the trees), giving a free accuracy estimate.
- Correctness checks:
  - A forest with 1 tree, no bootstrap and all features gives **exactly the
    same predictions** as our `DecisionTree`.
  - Compared with scikit-learn's `RandomForestClassifier` (reference only, not
    part of our solution), 50 trees, `max_features="sqrt"`:

| Task | Ours (OOB / val) | scikit-learn (OOB / val) |
|---|---|---|
| Image | 0.179 / 0.236 | 0.182 / 0.236 |
| Sentiment | 0.535 / 0.573 | 0.540 / 0.562 |

## 2. Random Forest vs single Decision Tree (`compare_*.png`)

| Task | Best single Decision Tree | 1 forest tree | Best Random Forest (200 trees) |
|---|---|---|---|
| Image | 0.125 | 0.079 | **0.325** (2.6×) |
| Sentiment | 0.499 | 0.398 | **0.601** (+10 points) |

- **One forest tree is worse than our best single tree**: it only sees a
  bootstrap sample and ~22 random features per split. Individually weaker, but
  every tree is *different*.
- **Combining many different trees is what wins**: each deep tree overfits in
  its own way, and averaging cancels much of that while the shared patterns add
  up. This is variance reduction.
- Training accuracy is 100% for almost every forest, yet validation keeps
  improving. For a forest, a large train/validation gap does not mean "getting
  worse" the way it does for a single tree: judge it on validation.

## 3. Number of trees (`trees_*.png`)

| Trees | 1 | 5 | 10 | 25 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|
| Image val | 0.079 | 0.099 | 0.136 | 0.188 | 0.236 | 0.282 | 0.308 | **0.325** |
| Sentiment val | 0.398 | 0.466 | 0.498 | 0.538 | 0.573 | **0.608** | 0.592 | 0.601 |

- **Image: still improving at 200 trees** (+1.7 points from 150 to 200). With 50
  classes and weak individual trees, many votes are needed before the right
  class reliably wins. More trees should help further.
- **Sentiment: levels off around 100 trees.** 0.608 / 0.592 / 0.601 differ by
  about 1 point, which is within the noise of a 2,400-sample validation set
  (about ±1 point). Beyond ~100 trees, extra trees only cost time.
- More trees never hurt accuracy, they only add training time (~1.9 s per tree
  on image, ~0.55 s on sentiment).

## 4. Effect of each setting (50 trees each, `sweeps_*.png`)

Baseline: `max_features="sqrt"`, bootstrap, Gini, unlimited depth, leaf size 1.

**Image**

| Setting | Values → validation accuracy | Note |
|---|---|---|
| `max_features` | log2 0.223 · sqrt 0.236 · 0.1 0.245 · **0.2 0.258** | Steady gain, but 52 s → 360 s |
| `max_depth` | 5 0.126 · 10 0.152 · 20 0.197 · **None 0.236** | Deeper is always better |
| `min_samples_leaf` | 1 0.236 · **5 0.249** · 20 0.217 | 5 is better *and* 2× faster |
| `bootstrap` | True 0.236 · **False 0.275** | Largest single gain |
| `criterion` | **gini 0.236** · entropy 0.210 | Entropy grew much shallower trees |

**Sentiment**

| Setting | Values → validation accuracy |
|---|---|
| `max_features` | log2 0.565 · sqrt 0.573 · **0.1 0.583** · 0.2 0.581 |
| `max_depth` | 5 0.568 · 10 0.566 · 20 0.568 · None 0.573 |
| `min_samples_leaf` | 1 0.573 · 5 0.571 · **20 0.583** |
| `bootstrap` | True 0.573 · False 0.580 |
| `criterion` | gini 0.573 · entropy 0.580 |

What this means:

- **Sentiment is insensitive to the settings**: every run lies between 0.565
  and 0.583, about the size of the noise. The number of trees matters far
  more than any other setting.
- **Depth: the forest does not need the limit the single tree needed.** The
  best single sentiment tree had to be cut at depth 5 (deeper trees overfit),
  but the forest does as well or better with unlimited depth, because averaging
  removes the overfitting. On image, deeper is clearly better.
- **More features per split help on image** (unusual: `sqrt` is the common
  default). The image features are ~85% zeros, so with only 22 random
  candidates many splits must choose from nearly empty features and are weak.
  More candidates make each tree stronger, and here that outweighs the trees
  becoming more alike. The price is time: 0.2 is ~4× slower than sqrt.
- **Turning bootstrap off helps image a lot (+3.9 points).** A bootstrap
  sample contains only ~63% of the distinct rows, and with 50 classes and just
  320 training rows per class, each tree loses a lot of data. The random
  feature subsets alone already make the trees different enough. Trade-off:
  without bootstrap there is no OOB estimate.
- **Slightly larger leaves (5) help image and halve the training time**, but
  20 is too coarse for 50 classes. For sentiment (3 classes, more rows per
  class), leaf size 20 is fine.

## 5. Soft vs hard voting

| Setting (image) | Soft | Hard |
|---|---|---|
| Unlimited depth, leaf 1 | 0.236 | 0.234 |
| `max_depth=5` | 0.126 | 0.095 |
| `max_depth=10` | 0.152 | 0.124 |
| `min_samples_leaf=5` | 0.249 | 0.209 |
| `min_samples_leaf=20` | 0.217 | 0.181 |

- Fully grown trees end in **pure leaves** (one class), so each tree's
  proportions are like [0, …, 1, …, 0] and averaging them is the same as
  counting votes: soft = hard.
- As soon as leaves are mixed (limited depth or larger leaves), soft voting
  also uses how *confident* each tree is, and it is clearly better (up to
  4 points). Same pattern on sentiment, with smaller gaps.

## 6. OOB score vs validation

- OOB is consistently **below** validation (image 200 trees: 0.274 vs 0.325;
  sentiment: 0.586 vs 0.601), because each row is judged by only ~37% of the
  trees, so OOB describes a smaller forest. The gap shrinks with more trees.
- It mostly ranks settings in the same order as validation (e.g. the
  `max_features` sweep), so it is a usable check when no validation set exists,
  e.g. after retraining on all the training data.

## 7. Difficult examples

- **Sentiment:** Neutral is still the hardest class, but improved the most:
  0.300 (single tree) → **0.492** (forest). Negative 0.703, Positive 0.609.
- **Image:** easiest classes 46 (0.80), 2 (0.68), 48 (0.61); hardest 9 (0.06),
  29 (0.07), 21, 27, 22. **Classes 9 and 29 were also the hardest for the
  single tree.**
- Most confused pairs: 3 → 2, 4 → 2, 1 → 3, 16 → 15, 37 → 39. The group
  {1, 2, 3, 4} is confused by the **Decision Tree, the Random Forest and the
  Neural Network** alike, so these classes are genuinely close in the feature
  space, not a weakness of one algorithm.

## 8. Comparison with the other models (validation accuracy)

| Task | Decision Tree | Random Forest | Neural Network |
|---|---|---|---|
| Image | 0.125 | 0.325 | ~0.50 |
| Sentiment | 0.499 | 0.601 | ~0.67 |

The forest closes a large part of the gap between a single tree and the neural
network, but trees still split on **one feature at a time**, while the network
combines all features at once, which suits these learned feature vectors better.

## 9. Caveats

- Sweeps used 50 trees to keep runtime reasonable; absolute numbers rise with
  more trees, but the comparison between settings is fair (same trees count,
  same seed).
- Each sweep changes one setting; combinations (e.g. no bootstrap +
  `max_features=0.2` + leaf 5) were not tested here and are checked separately
  before choosing the final model.
- Validation noise: about ±0.7 points on image (~30% accuracy, 4,000 rows),
  about ±1 point on sentiment (2,400 rows).

## 10. Combining the best settings (`final_candidates_*.csv`)

The sweeps changed one setting at a time, so the best settings were then
tested **together** (100 trees each, `experiments/rf_final.py --stage validate`):

| Image | Val | Time |
|---|---|---|
| baseline (sqrt, bootstrap, leaf 1) | 0.282 | 192 s |
| **no bootstrap, leaf 5** | **0.304** | **82 s** |
| no bootstrap, leaf 5, max_features 0.1 | 0.296 | 172 s |
| no bootstrap, leaf 5, max_features 0.2 | 0.279 | 334 s |

| Sentiment | Val | Time |
|---|---|---|
| **baseline** | **0.608** | 55 s |
| max_features 0.1, leaf 20 | 0.598 | 53 s |
| + no bootstrap | 0.591 | 49 s |
| + entropy | 0.603 | 54 s |

- **Image: settings interact.** More features per split helped *on its own*,
  but hurts once bootstrap is off. Without bootstrap every tree sees the same
  rows, so the random feature subsets are the **only** source of difference
  between trees; giving each split more features makes the trees more alike,
  and averaging similar trees helps less. "No bootstrap, leaf 5" is both the
  most accurate (+2.2 points over the baseline) and 2.3× faster.
- **Sentiment: nothing beats the defaults.** All candidates are within ~1.5
  points (the noise level), confirming that sentiment is insensitive to these
  settings. The simplest option was kept.

## 11. Final models and test predictions

Best candidate per task, retrained on **all** labelled rows (train + validation),
`experiments/rf_final.py --stage final`:

| Task | Settings | Trees | Training rows | Time |
|---|---|---|---|---|
| Image | sqrt, no bootstrap, leaf 5 | 300 | 20,000 | 307 s |
| Sentiment | sqrt, bootstrap, leaf 1 | 200 | 12,000 | 141 s (OOB 0.588) |

Test predictions: `results/rf_test_pred_image.csv`,
`results/rf_test_pred_sentiment.csv` (5,000 rows each, `id,label`).

**Sanity check: how the predictions are spread over the classes**

- **Image** (the test set has 100 images per class): classes 9 (26 predictions),
  29 (30), 22 (39), 27 (42) are rarely predicted; 46 (226), 47 (204), 25 (198)
  very often. These are exactly the hardest and easiest classes on validation:
  easy classes attract uncertain samples, hard classes rarely win a vote.
- **Sentiment: evidence of label shift.**

| | Negative | Neutral | Positive |
|---|---|---|---|
| Validation, true | 800 (33%) | 800 (33%) | 800 (33%) |
| Validation, predicted by the forest | 910 (38%) | 740 (31%) | 750 (31%) |
| **Test, predicted by the forest** | **2,484 (50%)** | 1,351 (27%) | 1,165 (23%) |

  On validation, where the truth is balanced, the forest leans only slightly
  towards Negative (+5 points). That cannot explain 50% Negative on the test
  set, so the **test set most likely contains more negative texts than the
  balanced training set** (label shift). Consequences: the Kaggle score can
  differ from the validation accuracy, and the per-class accuracies matter
  (Negative is the forest's strongest class, 0.703 on validation). We do not
  adjust the model using the test features, since models must be trained only
  on the provided labelled data.

## Suggested slides

1. `compare_image.png` / `compare_sentiment.png`: tree vs forest.
2. `trees_image.png`: accuracy vs number of trees, still rising.
3. `sweeps_image.png`: max_features and bootstrap effects.
4. The soft vs hard voting table (section 5).
5. The verification table (section 1).