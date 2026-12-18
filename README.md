# Image and Sentiment Classification

A machine learning framework for benchmarking supervised and unsupervised learning algorithms on high-dimensional image and sentiment datasets.

The project features from-scratch implementations of K-Nearest Neighbours, K-Means, Decision Trees and Random Forest, alongside a PyTorch neural network. Systematic hyperparameter optimization, feature preprocessing and ensemble techniques are evaluated to improve classification performance. 

A hybrid neural network and KNN ensemble achieved 62.8% validation accuracy on a 50-class image classification task, and a neural network ensemble anchieved 67.1% validation accuracy on a 3-class sentiment classification.


## Datasets and evaluation

| Task | Features | Classes | Train | Validation | Unlabelled test |
|---|---:|---:|---:|---:|---:|
| Visual object recognition | 500 | 50 | 16,000 | 4,000 | 5,000 |
| Sentiment classification (BERT features) | 768 | 3 | 9,600 | 2,400 | 5,000 |

We used a fixed, stratified 80/20 train-validation split (seed 42). All models were evaluated on the same validation examples; preprocessing statistics were fitted on training data only. Accuracy is the main supervised evaluation metric.

## Results

| Classifier | Image validation accuracy | Sentiment validation accuracy |
|---|---:|---:|
| Decision tree | 12.5% | 49.9% |
| Random forest | 32.5% | 60.1% |
| k-NN | 53.4% | 57.5% |
| Neural network (three-seed ensemble) | 51.7% | **67.1%** |
| Neural network + k-NN probability blend | **62.8%** | — |

These are validation results from saved team experiments, not independent test-set performance. The blend uses a separate probability-producing k-NN configuration; the standalone classifier results above refer to the k-NN hyperparameter experiments. The selected image blend used 40% k-NN and 60% neural network probabilities.

The sentiment clustering experiments found weak agreement between clusters and true sentiment labels (adjusted Rand index and normalized mutual information near zero), showing that good supervised features need not form well-separated unsupervised class clusters.

## My contributions — Thomas Acuna

- Implemented k-NN in NumPy with Euclidean, Manhattan, and cosine distances; batched distance calculations; majority and distance-weighted voting; and handling for exact matches.
- Designed experiments comparing values of k, distance metrics, standardization, and voting methods. The best standalone image configuration used k=1 and standardized cosine distance; sentiment favored k=20 and unstandardized Euclidean distance.
- Implemented k-means clustering in NumPy, including k-means++ seeding, multiple restarts, convergence checks, and empty-cluster handling.
- Evaluated clustering with inertia, adjusted Rand index (ARI), and normalized mutual information (NMI).
- Contributed validation predictions, experimental analysis, and the collaborative technical report.

## Team and attribution

| Contributor | Responsibilities |
|---|---|
| Thomas Acuna | k-NN, k-means, experiments and technical report |
| Ali Kotb | Data splitting, neural network training, tuning and evaluation |
| Durid Danhash | Decision tree, random forest, experiments and evaluation |


## Repository structure

```text
src/           Model implementations and shared preprocessing
experiments/   Experiment runners, comparisons and prediction generation
results/       Aggregate metrics, plots, and model analyses
data/          Fixed split indices; dataset CSVs are not distributed
submissions/   Local generated submission files (ignored)
```

## Reproduce the experiments

The original project targets Python 3.12. Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Full reproduction requires authorized access to the original COMP 472 competition datasets. This repository does not redistribute them. If you have authorized access, place `image_train.csv`, `image_test.csv`, `sentiment_train.csv`, `sentiment_test.csv`, and `sample_submission.csv` in `data/`. Use the original data order with the recorded split indices.

Run commands from the repository root:

```bash
python -m experiments.check_split
python -m experiments.knn_experiments
python -m experiments.knn_save_predictions
python -m experiments.clustering_experiments
python -m experiments.dt_experiments
python -m experiments.rf_experiments
python -m experiments.nn_experiments
python -m experiments.nn_ensemble_val --task image --seeds 3
python -m experiments.nn_ensemble_val --task sentiment --seeds 3
```

Full experiments may be computationally expensive. The saved aggregate results can be inspected without downloading data or retraining models. See `results/` for details. Dependency versions are not yet pinned, and exact numerical reproduction may vary by environment.
