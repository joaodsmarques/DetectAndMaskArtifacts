"""Seed study, artifact detection (classification) on the TCGA artifact dataset.

Trains every model of MODELS with every seed of SEEDS, keeps no weights, and saves the
results of each run (metrics of the best epoch) to RESULTS_DIR/<run_name>.json.
At the end, writes RESULTS_DIR/summary.csv with the mean and std over seeds per model
(see seed_study_summary.py, which can also be run on its own at any time).

    python launch_artifact_runs_classification.py

Each run is a separate process. Runs are queued and start as soon as a GPU slot is free.
Runs whose results file already exists are skipped, so after a crash just launch it again.
The output of each run goes to logs/<run_name>.log
"""

import os
import queue
import subprocess
import sys
import threading
import time

from seed_study_summary import summarize

# Tasks to study: "binary_classification" and/or "multilabel_classification"
TASKS = ["binary_classification"]

SEEDS = [4, 44, 444, 4444, 5]  # the seed also changes the train / validation split

# (arg_model, encoder_name, extra arguments). Keys are command line arguments of artifact_detection.py.
# Foundation models (uni2h / virchow2): encoder_name is not used; same training setup as
# codigo_beatriz (head lr 1e-3, encoder lr 1e-5, AdamW + warmup + cosine, bf16).
MODELS = [
    ("efficientnet", "efficientnet-b4", {}),
    ("efficientnet", "efficientnet-b5", {}),
    ("resnet", "resnet50", {}),
    ("resnet", "resnet101", {}),
    ("uni2h", "vit", {"freeze_mode": "partial"}),  # last 8 of 24 blocks fine-tuned
    ("uni2h", "vit", {"freeze_mode": "full"}),
    ("virchow2", "vit", {"freeze_mode": "partial"}),  # last 11 of 32 blocks fine-tuned
    ("virchow2", "vit", {"freeze_mode": "full"}),
]

# Same for every run (Loss: BCE_logits; best epoch chosen by AUC / macro AUC)
COMMON = {
    "dataset_type": "artifact",
    "loss_func": "BCE_logits",
    "lr": 0.001,
    "batch_size": 8,
    "max_epochs": 25,
    "no_save": True,  # no weights, only the results
    "wandb": False,  # True: log online to wandb (needs internet access from the cluster)
}

RUNS = [
    {"task": task, "arg_model": model, "encoder_name": encoder, **COMMON, **extra, "seed": seed}
    for task in TASKS
    for model, encoder, extra in MODELS
    for seed in SEEDS
]

# GPUs to use and how many runs can share each GPU at the same time.
GPUS = [2, 3]  # detection (classification) uses GPUs 2 and 3
RUNS_PER_GPU = 1

# This launcher lives in model_training_scripts/, next to artifact_detection.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
SCRIPT = os.path.join(SCRIPT_DIR, "artifact_detection.py")
LOG_DIR = os.path.join(BASE_DIR, "logs")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "seed_study_classification")


def build_run_name(run):
    # CNNs: model + encoder | foundation models: model + freeze mode
    variant = run.get("freeze_mode", run["encoder_name"])
    return (
        f"{run['task']}_{run['dataset_type']}_{run['arg_model']}_{variant}"
        f"_{run['loss_func']}_seed{run['seed']}"
    )


def build_command(run, gpu, name, results_path):
    command = [
        sys.executable, SCRIPT,
        "--device", str(gpu),
        "--run_name", name,
        "--results_json", results_path,
    ]
    for key, value in run.items():
        if isinstance(value, bool):  # flags: --wandb, --no_save, --no_hd95_val, ...
            if value:
                command.append(f"--{key}")
        else:
            command += [f"--{key}", str(value)]
    return command


def run_worker(gpu, jobs, results):
    while True:
        try:
            run = jobs.get_nowait()
        except queue.Empty:
            return

        name = build_run_name(run)
        log_path = os.path.join(LOG_DIR, f"{name}.log")
        results_path = os.path.join(RESULTS_DIR, f"{name}.json")
        command = build_command(run, gpu, name, results_path)

        print(f"[GPU {gpu}] start  {name}  (log: {log_path})", flush=True)
        start = time.time()
        with open(log_path, "w") as log_file:
            # cwd = training scripts folder, so wandb / lightning folders go where they always went
            return_code = subprocess.call(
                command, stdout=log_file, stderr=subprocess.STDOUT, cwd=SCRIPT_DIR
            )
        minutes = (time.time() - start) / 60

        status = "done " if return_code == 0 else f"FAILED (exit code {return_code})"
        print(f"[GPU {gpu}] {status} {name}  ({minutes:.1f} min)", flush=True)
        results.append((name, return_code))


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    names = [build_run_name(run) for run in RUNS]
    duplicated = {n for n in names if names.count(n) > 1}
    if duplicated:
        raise ValueError(f"Runs with the same name (would overwrite each other): {duplicated}")

    jobs = queue.Queue()
    skipped = 0
    for run, name in zip(RUNS, names):
        if os.path.exists(os.path.join(RESULTS_DIR, f"{name}.json")):
            skipped += 1  # already finished in an earlier launch
        else:
            jobs.put(run)
    print(f"{len(RUNS)} runs: {jobs.qsize()} to do, {skipped} already done. Results: {RESULTS_DIR}")

    results = []
    workers = [
        threading.Thread(target=run_worker, args=(gpu, jobs, results))
        for gpu in GPUS
        for _ in range(RUNS_PER_GPU)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    failed = [name for name, code in results if code != 0]
    print(f"\nFinished {len(results)} runs, {len(failed)} failed")
    for name in failed:
        print(f"  FAILED: {name} (see {LOG_DIR}/{name}.log)")

    summarize(RESULTS_DIR)


if __name__ == "__main__":
    main()
