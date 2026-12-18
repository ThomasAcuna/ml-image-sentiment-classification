#Reproducible k-NN experiments for COMP 472.

#Run from the project root (where ``src/`` and ``results/`` live):

 #   python knn_experiments.py --list
 #   python knn_experiments.py --experiment 2 --dry-run
 #   python knn_experiments.py --experiment 3
 #   python knn_experiments.py --experiment all

#Optional filters: --dataset image, --k 3 5, --metric cosine
#Custom tests:      --experiment custom --k 7 --metric cosine --normalize --weighted


import argparse
import csv
import os
import tempfile
from pathlib import Path

from src.knn import evaluate_knn

RESULTS_DIR = Path("results/knn")
DATASETS = ("image", "sentiment")
K_VALUES = (1, 3, 5, 10, 20)
METRICS = ("euclidean", "manhattan", "cosine")
COLUMNS = ("dataset", "k", "distance_metric", "weighted_voting", "normalized", "accuracy")

# Each preset changes one important design choice at a time.
EXPERIMENTS = {
    "1": {
        "name": "Effect of k (Euclidean, no normalization or weighting)",
        "file": "knn_01_k_values_euclidean.csv",
        "metrics": ("euclidean",),
        "normalized": False,
        "weighted": False,
    },
    "2": {
        "name": "Effect of distance metric (no normalization or weighting)",
        "file": "knn_02_distance_metrics.csv",
        "metrics": METRICS,
        "normalized": False,
        "weighted": False,
    },
    "3": {
        "name": "Effect of normalization (unweighted, all metrics)",
        "file": "knn_03_feature_normalization.csv",
        "metrics": METRICS,
        "normalized": True,
        "weighted": False,
    },
    "4": {
        "name": "Effect of weighted voting (unnormalized, all metrics)",
        "file": "knn_04_weighted_voting.csv",
        "metrics": METRICS,
        "normalized": False,
        "weighted": True,
    },
}


def parse_bool(value):
    value = str(value).strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def parse_accuracy(value):
    """Accept decimals such as 0.53075 or percentages such as '53.08%'."""
    value = str(value).strip()
    if value.endswith("%"):
        return float(value[:-1]) / 100
    return float(value)


def make_key(dataset, k, metric, weighted, normalized):
    return (str(dataset).strip().lower(), int(k), str(metric).strip().lower(),
            bool(weighted), bool(normalized))


def load_results(path):
    """Read standardized CSVs and both original Experiment 1/2 formats."""
    results = {}
    if not path.exists():
        return results, False

    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or [])
        if set(COLUMNS) <= fields:
            old_format = False
            for row in reader:
                if not row["accuracy"].strip():
                    continue
                key = make_key(row["dataset"], row["k"], row["distance_metric"],
                               parse_bool(row["weighted_voting"]),
                               parse_bool(row["normalized"]))
                results[key] = parse_accuracy(row["accuracy"])
        elif {"dataset", "k", "metric", "weighted", "normalized", "accuracy"} <= fields:
            old_format = True  # Original Experiment 1
            for row in reader:
                if not row["accuracy"].strip():
                    continue
                key = make_key(row["dataset"], row["k"], row["metric"],
                               parse_bool(row["weighted"]),
                               parse_bool(row["normalized"]))
                results[key] = parse_accuracy(row["accuracy"])
        elif {"Dataset", "k", "Euclidean", "Manhattan", "Cosine"} <= fields:
            old_format = True  # Original Experiment 2 (one column per metric)
            for row in reader:
                for metric in METRICS:
                    value = (row.get(metric.capitalize()) or "").strip()
                    if value:
                        key = make_key(row["Dataset"], row["k"], metric, False, False)
                        results[key] = parse_accuracy(value)
        else:
            raise ValueError(f"Unrecognized CSV format in {path}: {reader.fieldnames}")
    return results, old_format


def save_results(path, results):
    """Write via an atomic rename to reduce risk of partial CSV files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent,
            prefix=f".{path.stem}_", suffix=".tmp", delete=False
        ) as file:
            temp_name = file.name
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            for dataset, k, metric, weighted, normalized in sorted(results):
                key = (dataset, k, metric, weighted, normalized)
                writer.writerow({
                    "dataset": dataset,
                    "k": k,
                    "distance_metric": metric,
                    "weighted_voting": weighted,
                    "normalized": normalized,
                    "accuracy": repr(results[key]),
                })
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def run_experiment(number, args):
    if number == "custom":
        config = {
            "name": "Custom k-NN configurations",
            "file": "knn_05_custom.csv",
            "metrics": METRICS,
            "normalized": args.normalize,
            "weighted": args.weighted,
        }
    else:
        config = EXPERIMENTS[number]
        if args.normalize or args.weighted:
            raise ValueError("--normalize and --weighted are for --experiment custom only")

    datasets = args.dataset or DATASETS
    k_values = args.k or K_VALUES
    metrics = args.metric or config["metrics"]
    if number != "custom" and any(m not in config["metrics"] for m in metrics):
        raise ValueError(f"Experiment {number} supports only: {', '.join(config['metrics'])}")

    path = RESULTS_DIR / config["file"]
    results, old_format = load_results(path)
    planned = [make_key(dataset, k, metric, config["weighted"], config["normalized"])
               for dataset in datasets for k in k_values for metric in metrics]
    missing = [key for key in planned if key not in results]

    print(f"\nExperiment {number}: {config['name']}")
    print(f"Output: {path}")
    print(f"Configurations: {len(planned)} | already saved: {len(planned) - len(missing)}"
          f" | remaining: {len(missing)}")
    if args.dry_run:
        print("Dry run: no calculations or file changes.")
        return

    # Migrate the original CSV layout without rerunning completed cases.
    if old_format:
        save_results(path, results)
        print("Converted existing CSV to standardized columns.")

    for dataset, k, metric, weighted, normalized in planned:
        key = (dataset, k, metric, weighted, normalized)
        if key in results:
            print(f"SKIP {dataset} | k={k} | {metric} | norm={normalized} | weighted={weighted}")
            continue
        print(f"RUN  {dataset} | k={k} | {metric} | norm={normalized} | weighted={weighted}",
              flush=True)
        accuracy = float(evaluate_knn(dataset, k=k, metric=metric,
                                      weighted=weighted, normalize=normalized))
        if not 0 <= accuracy <= 1:
            raise ValueError(f"Classifier returned invalid accuracy: {accuracy}")
        results[key] = accuracy
        save_results(path, results)
        print(f"     Accuracy: {accuracy:.2%} (saved)", flush=True)

    print(f"Finished Experiment {number}. CSV: {path}")


def main():
    parser = argparse.ArgumentParser(description="Run selected k-NN experiment(s).")
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all", "custom"],
                        help="Experiment number, 'all', or 'custom'")
    parser.add_argument("--list", action="store_true", help="Show available experiments")
    parser.add_argument("--dry-run", action="store_true", help="Preview without computing/writing")
    parser.add_argument("--dataset", nargs="+", choices=DATASETS,
                        help="Limit to one or both datasets")
    parser.add_argument("--k", nargs="+", type=int, help="Limit to specified k values")
    parser.add_argument("--metric", nargs="+", choices=METRICS,
                        help="Limit to specified metrics")
    parser.add_argument("--normalize", action="store_true", help="Custom: enable normalization")
    parser.add_argument("--weighted", action="store_true", help="Custom: enable weighted voting")
    args = parser.parse_args()

    if args.list:
        for n, config in EXPERIMENTS.items():
            print(f"{n}: {config['name']} -> results/{config['file']}")
        print("custom: user-selected parameters -> results/knn_05_custom.csv")
        return
    if args.experiment is None:
        parser.error("Choose --experiment 1, 2, 3, 4, all, or custom (or use --list)")
    if args.k and any(k <= 0 for k in args.k):
        parser.error("Every k value must be a positive integer")
    if args.experiment == "all" and (args.normalize or args.weighted):
        parser.error("--normalize/--weighted apply to custom experiments only")

    numbers = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    for number in numbers:
        run_experiment(number, args)


if __name__ == "__main__":
    main()
