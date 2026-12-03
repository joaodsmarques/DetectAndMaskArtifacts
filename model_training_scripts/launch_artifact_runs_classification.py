"""Launch several model_training_scripts/artifact_detection.py trainings in parallel.

Edit RUNS (and GPUS / RUNS_PER_GPU) below, then:
    python launch_artifact_runs.py

Each run is a separate process. Runs are queued and start as soon as a GPU slot is free.
The output of each run goes to logs/<run_name>.log
"""

import os
import queue
import subprocess
import sys
import threading
import time

# One dict per run. Keys are the command line arguments of artifact_detection.py:
#   task          : "segmentation", "binary_classification", "multilabel_classification"
#   dataset_type  : "artifact", "target", "interpolai" (classification only with "artifact")
#   arg_model     : seg: "unet", "unetpp", "deeplab", "efficientunetpp", "segformer" | cls: "efficientnet", "resnet"
#   encoder_name  : e.g. "resnet50", "timm-efficientnet-b5"
#   loss_func     : seg: "cross_entropy", "focal_loss", "dice_loss", "dice_ce_loss" | cls: "BCE_logits", "focal_loss"
#   optional      : lr, max_epochs, batch_size, weight_decay, seed, num_workers, wandb (True/False),
#                   no_save (True/False), no_hd95_val (True/False)

# Artifact detection: binary classification (artifact present or not), 1 run per model.
# Loss: BCE_logits (positives ~36% of the crops, mild imbalance; best epoch chosen by AUC).
# The ViT uses a lower lr: 1e-3 with Adam is usually too high to fine-tune a transformer.
RUNS = [
    {
        "task": "binary_classification",
        "dataset_type": "artifact",
        "arg_model": model,
        "encoder_name": encoder,
        "loss_func": "BCE_logits",
        "lr": lr,
        "batch_size": 8,
        "max_epochs": 25,
        "seed": 42,
        "wandb": True,  # log online (the CLI default is offline)
    }
    for model, encoder, lr in [
        ("efficientnet", "efficientnet-b4", 0.001),
        ("efficientnet", "efficientnet-b5", 0.001),
        ("resnet", "resnet50", 0.001),
        ("resnet", "resnet101", 0.001),
        ("vit", "vit_base_patch16_224", 0.0001),
    ]
]

# InterpolAI segmentation (normal tissue segmentation task)
"""
RUNS = [
    {
        "task": "segmentation",
        "dataset_type": "interpolai",
        "arg_model": model,
        "encoder_name": "resnet50",
        "loss_func": "dice_ce_loss",
        "lr": 0.0005,
    }
    for model in ["unet", "deeplab"]
]"""

# Artifact detection (binary and multilabel classification)
"""
RUNS = [
    {
        "task": task,
        "dataset_type": "artifact",
        "arg_model": "efficientnet",
        "encoder_name": "efficientnet-b5",
        "loss_func": "BCE_logits",
        "lr": 0.0005,
    }
    for task in ["binary_classification", "multilabel_classification"]
]"""

# GPUs to use and how many runs can share each GPU at the same time.
GPUS = [0, 1]
RUNS_PER_GPU = 1
MAX_EPOCHS = 20  # used when a run does not set max_epochs

# This launcher lives in model_training_scripts/, next to artifact_detection.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # artifact_detection/
SCRIPT = os.path.join(SCRIPT_DIR, "artifact_detection.py")
LOG_DIR = os.path.join(BASE_DIR, "logs")


def build_run_name(run):
    # Same name as the training script default, plus the seed if given
    # (so runs with different seeds do not overwrite the same saved model).
    name = f"{run['task']}_{run['dataset_type']}_{run['arg_model']}_{run['encoder_name']}_{run['loss_func']}"
    if "seed" in run:
        name += f"_seed{run['seed']}"
    return name


def build_command(run, gpu, name):
    command = [sys.executable, SCRIPT, "--device", str(gpu), "--run_name", name]
    run = {"max_epochs": MAX_EPOCHS, **run}
    for key, value in run.items():
        if isinstance(value, bool):  # flags: --wandb, --no_save, --no_hd95_val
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
        command = build_command(run, gpu, name)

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

    names = [build_run_name(run) for run in RUNS]
    duplicated = {n for n in names if names.count(n) > 1}
    if duplicated:
        raise ValueError(
            f"Runs with the same name (would overwrite each other): {duplicated}"
        )

    jobs = queue.Queue()
    for run in RUNS:
        jobs.put(run)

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


if __name__ == "__main__":
    main()
