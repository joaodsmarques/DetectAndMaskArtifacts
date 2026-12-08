"""Mean and standard deviation over seeds of the results written by artifact_detection.py --results_json.

Each run writes one JSON file (one model, one seed). This groups the runs that differ only in the
seed and writes, in the results folder:
    all_runs.csv   one row per run (per seed)
    summary.csv    one row per model: mean and std of every metric, number of seeds
and prints a ranking per task.

Segmentation: "acc" in the JSON / CSV files is the per-class recall (TP / (TP + FN)), shown as "recall".

Metrics are those of the best epoch (chosen on the validation set), evaluated on the validation set.
The seed also changes the train / validation split, so the std includes the split variability.

Usage (the launchers call it at the end, but it can be run at any time, e.g. while runs are going):
    python seed_study_summary.py <results_dir>
"""

import glob
import json
import os
import re
import sys

import pandas as pd

# Metric used to rank the models of each task (higher is better), and the metrics in the printout
MAIN_METRIC = {
    "binary_classification": "test_auc_epoch",
    "multilabel_classification": "test_auc_macro",
    "segmentation": "test_dice_epoch",
}
PRINTED_METRICS = {
    "binary_classification": ["test_auc_epoch", "test_f1_epoch", "test_acc_epoch",
                              "test_precision_epoch", "test_recall_epoch"],
    "multilabel_classification": ["test_auc_macro", "test_f1_macro", "test_acc_macro",
                                  "test_precision_macro", "test_recall_macro"],
    "segmentation": ["test_dice_epoch", "test_hd95_epoch", "test_precision_epoch", "test_acc_epoch"],
}
# Segmentation "acc" is computed per class (MulticlassAccuracy, average=None) = TP / (TP + FN),
# i.e. the per-class recall; its macro average (no background) is the macro recall.
DISPLAY_NAMES = {"segmentation": {"acc": "recall"}}
SEG_CLASSES = ["Fold", "DarkSpot", "PenMarker", "Bubble", "OutOfFocus", "Tissue"]
CONFIG_COLUMNS = ["task", "dataset_type", "model", "encoder", "freeze_mode", "loss_func"]


def load_runs(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as f:
            record = json.load(f)
        metrics = record.pop("metrics")
        record["config"] = re.sub(r"_seed\d+$", "", record["run_name"])
        rows.append({**record, **metrics})
    return pd.DataFrame(rows)


def summarize(results_dir):
    runs = load_runs(results_dir)
    if runs.empty:
        print(f"No results in {results_dir}")
        return None

    runs.to_csv(os.path.join(results_dir, "all_runs.csv"), index=False)
    metric_columns = [c for c in runs.columns if c.startswith("test_")] + ["best_epoch", "train_minutes"]

    grouped = runs.groupby("config", sort=False)
    summary = grouped[CONFIG_COLUMNS].first()
    summary["n_seeds"] = grouped.size()
    summary["seeds"] = grouped["seed"].apply(lambda s: " ".join(str(x) for x in sorted(s)))
    mean = grouped[metric_columns].mean()
    std = grouped[metric_columns].std(ddof=1)  # sample std (NaN with a single seed)
    for column in metric_columns:
        summary[f"{column}_mean"] = mean[column]
        summary[f"{column}_std"] = std[column]
    summary = summary.reset_index()

    # Rank the models of each task by their main metric
    ordered = []
    for task, part in summary.groupby("task", sort=False):
        main = f"{MAIN_METRIC.get(task, metric_columns[0])}_mean"
        ordered.append(part.sort_values(main, ascending=False))
    summary = pd.concat(ordered)
    summary.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    # Printout: mean ± std of the main metrics
    for task, part in summary.groupby("task", sort=False):
        print(f"\n=== {task} (ranked by {MAIN_METRIC.get(task)}, mean ± std over seeds) ===")
        printed = [m for m in PRINTED_METRICS.get(task, []) if f"{m}_mean" in part.columns]
        table = pd.DataFrame({"model": part["config"], "seeds": part["n_seeds"]})
        for m in printed:
            name = m.removeprefix("test_").removesuffix("_epoch")
            name = DISPLAY_NAMES.get(task, {}).get(name, name)
            table[name] = [
                f"{mu:.4f} ± {sd:.4f}" if pd.notna(sd) else f"{mu:.4f}"
                for mu, sd in zip(part[f"{m}_mean"], part[f"{m}_std"])
            ]
        print(table.to_string(index=False))

        # Segmentation: per class Dice / precision / recall (mean ± std over seeds)
        if task == "segmentation":
            for metric, label in [("dice", "Dice"), ("precision", "precision"), ("acc", "recall"), ("hd95", "HD95")]:
                columns = [c for c in SEG_CLASSES if f"test_{metric}_{c}_mean" in part.columns]
                if not columns:
                    continue
                per_class = pd.DataFrame({"model": part["config"]})
                for c in columns:
                    per_class[c] = [
                        f"{mu:.3f} ± {sd:.3f}" if metric != "hd95" else f"{mu:.0f} ± {sd:.0f}"
                        for mu, sd in zip(part[f"test_{metric}_{c}_mean"], part[f"test_{metric}_{c}_std"])
                    ]
                print(f"\n  Per class {label}:")
                print(per_class.to_string(index=False))

    print(f"\nSaved {os.path.join(results_dir, 'summary.csv')} and all_runs.csv")
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    summarize(sys.argv[1])
