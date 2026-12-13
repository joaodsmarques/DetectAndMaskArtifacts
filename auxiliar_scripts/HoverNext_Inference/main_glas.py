"""
Copyright (C) 2026. Licensed under GPL-3.0 (see LICENSE); uses code from HoVer-NeXt
(https://github.com/digitalpathologybern/hover_next_inference).

HoVer-NeXt inference on the GlaS subset of Lizard (512 x 512 tiles, 0.5 um/px) and
evaluation with the same metrics as the training script (artifact_detection.py).

Pipeline
  1. HoVer-NeXt inference + post-processing (src/inference.py, src/post_process.py,
     slightly adapted, see the note at the top of each modified file) on every glas_*
     image listed in info.csv. The image is NOT resized: the network works on
     256 x 256 windows and the tiles are 20x (0.5 um/px), the resolution the model
     was trained on.
  2. The instance map + per-instance class is turned into a semantic map
     (0 = background, 1..6 = Lizard nuclei classes). The model predicts the 7th class
     "mitosis" (Lizard-Mitosis weights): it is relabelled as Epithelial (class 2).
  3. The ground truth (Labels/*.mat) is turned into the same kind of semantic map.
  4. Metrics, the same ones (and the same classes) as artifact_detection.py:
     per-class pixel accuracy (recall), precision, Dice (F1) and HD95, accumulated over
     the whole set; macro average WITHOUT the background class.

Classes (Lizard)
  1 Neutrophil, 2 Epithelial, 3 Lymphocyte, 4 Plasma, 5 Eosinophil, 6 Connective tissue
"""

import argparse
import json
import os
import warnings
from timeit import default_timer as timer

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import zarr
from monai.metrics import compute_hausdorff_distance
from torchmetrics import Metric
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
)

from src.inference import get_inference_setup, inference_main
from src.post_process import post_process_main

CLASS_NAMES = [
    "Background",
    "Neutrophil",
    "Epithelial",
    "Lymphocyte",
    "Plasma",
    "Eosinophil",
    "Connective",
]
NUM_CLASSES = len(CLASS_NAMES)  # background + 6 nuclei classes
KEEP_CLASSES = list(range(1, NUM_CLASSES))  # background excluded from the macro average
# BGR colours for viewing: bg black, neutrophil, epithelial, lymphocyte, plasma, eosinophil, connective
PALETTE_BGR = np.array(
    [[0, 0, 0], [0, 0, 255], [0, 200, 0], [255, 100, 0], [0, 255, 255], [255, 0, 255], [0, 165, 255]],
    dtype=np.uint8,
)
EPITHELIAL = 2
MITOSIS = 7  # 7th output of the Lizard-Mitosis models


########################################################################################
# Semantic maps
########################################################################################
def instances_to_semantic(inst_map, ids, classes, mitosis_to=EPITHELIAL):
    """
    inst_map: (H, W) instance ids; ids / classes: per-instance id and class.
    Returns a (H, W) uint8 map with 0 = background and 1..6 = nuclei class, and the
    number of instances that were relabelled from mitosis.
    """
    ids = np.asarray(ids, dtype=np.int64).ravel()
    classes = np.asarray(classes, dtype=np.int64).ravel()
    n_mitosis = int((classes == MITOSIS).sum())
    classes = np.where(classes == MITOSIS, mitosis_to, classes)
    lut = np.zeros(max(int(inst_map.max()), int(ids.max(initial=0))) + 1, dtype=np.uint8)
    lut[ids] = classes
    return lut[inst_map], n_mitosis


def load_gt_semantic(mat_path):
    m = sio.loadmat(mat_path)
    sem, _ = instances_to_semantic(m["inst_map"], m["id"], m["class"])
    return sem, np.asarray(m["class"]).ravel()


def load_prediction(output_dir):
    """Reads the HoVer-NeXt post-processing output of one image."""
    z = zarr.open(os.path.join(output_dir, "pinst_pp.zip"), mode="r")
    inst_map = np.asarray(z[:])
    if inst_map.ndim == 3:  # (1, H, W) for image input
        inst_map = inst_map[0]
    with open(os.path.join(output_dir, "class_inst.json")) as f:
        cls_dict = json.load(f)  # {instance id: [class, [tile, cy, cx]]}
    ids = [int(k) for k in cls_dict]
    classes = [v[0] for v in cls_dict.values()]
    sem, n_mitosis = instances_to_semantic(inst_map, ids, classes)
    return sem, np.asarray(classes), n_mitosis


########################################################################################
# HD95 (image-diagonal penalty), copied from artifact_detection.py
########################################################################################
class HD95PerClass(Metric):
    """
    95th percentile Hausdorff distance (in pixels) per class, averaged over images.
    - class absent in GT and prediction -> image ignored for that class
    - class present in only one of them -> penalty = image diagonal
    """

    full_state_update = False

    def __init__(self, num_classes, classes_to_compute=None):
        super().__init__()
        self.num_classes = num_classes
        self.classes_to_compute = (
            list(range(num_classes))
            if classes_to_compute is None
            else list(classes_to_compute)
        )
        self.add_state(
            "hd_sum",
            default=torch.zeros(num_classes, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "hd_count",
            default=torch.zeros(num_classes, dtype=torch.float64),
            dist_reduce_fx="sum",
        )

    def update(self, preds, target):
        # preds, target: (B, H, W) class index maps
        classes = torch.tensor(self.classes_to_compute, device=preds.device)
        pred_oh = (preds.unsqueeze(1) == classes.view(1, -1, 1, 1)).float().cpu()
        gt_oh = (target.unsqueeze(1) == classes.view(1, -1, 1, 1)).float().cpu()

        pred_present = pred_oh.flatten(2).sum(-1) > 0
        gt_present = gt_oh.flatten(2).sum(-1) > 0
        both = pred_present & gt_present
        only_one = pred_present ^ gt_present

        H, W = target.shape[-2:]
        hd = torch.zeros(both.shape, dtype=torch.float64)
        if both.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # MONAI warns for every empty mask
                hd_monai = compute_hausdorff_distance(
                    pred_oh, gt_oh, include_background=True, percentile=95
                ).double()
            hd[both] = hd_monai[both]
        hd[only_one] = float(np.sqrt(H**2 + W**2))

        valid = both | only_one
        self.hd_sum[classes] += hd.sum(0).to(self.hd_sum.device)
        self.hd_count[classes] += valid.sum(0).double().to(self.hd_count.device)

    def compute(self):
        return torch.where(
            self.hd_count > 0,
            self.hd_sum / self.hd_count.clamp(min=1),
            torch.full_like(self.hd_sum, float("nan")),
        )


########################################################################################
# Metrics (same definitions as LitSegModel in artifact_detection.py)
########################################################################################
class SegMetrics:
    def __init__(self):
        self.acc = MulticlassAccuracy(num_classes=NUM_CLASSES, average=None)
        self.precision = MulticlassPrecision(num_classes=NUM_CLASSES, average=None)
        self.dice = MulticlassF1Score(num_classes=NUM_CLASSES, average=None)
        self.hd95 = HD95PerClass(num_classes=NUM_CLASSES, classes_to_compute=KEEP_CLASSES)

    def update(self, pred_sem, gt_sem):
        preds = torch.from_numpy(pred_sem.astype(np.int64))[None]  # (1, H, W)
        target = torch.from_numpy(gt_sem.astype(np.int64))[None]
        self.acc.update(preds, target)
        self.precision.update(preds, target)
        self.dice.update(preds, target)
        self.hd95.update(preds, target)

    def compute(self):
        """DataFrame: one row per class + the macro average without background."""
        values = {
            "Accuracy": self.acc.compute(),
            "Precision": self.precision.compute(),
            "Dice": self.dice.compute(),
            "HD95": self.hd95.compute(),
        }
        rows = []
        for i, name in enumerate(CLASS_NAMES):
            rows.append({"Class": name, **{k: float(v[i]) for k, v in values.items()}})
        rows.append(
            {
                "Class": "Macro (no bg)",
                **{k: float(v[KEEP_CLASSES].nanmean()) for k, v in values.items()},
            }
        )
        return pd.DataFrame(rows)


########################################################################################
# Main
########################################################################################
def select_images(args):
    info = pd.read_csv(args.info_csv)
    sel = info[info["Filename"].str.startswith(args.prefix)]
    names = sel["Filename"].tolist()
    if args.limit:
        names = names[: args.limit]
    return names


def main(args):
    on_cpu = not torch.cuda.is_available()
    if on_cpu:
        print(
            "No GPU available: running on CPU (slow). Expect roughly 11 s per TTA view "
            "per image with the large model; lower --tta to go faster."
        )

    os.makedirs(args.output_root, exist_ok=True)
    pred_dir = os.path.join(args.output_root, "pred_semantic")
    os.makedirs(pred_dir, exist_ok=True)
    color_dir = os.path.join(args.output_root, "pred_semantic_color")  # for viewing
    os.makedirs(color_dir, exist_ok=True)

    names = select_images(args)
    print(f"{len(names)} images ({args.prefix}*), model {args.cp}")

    params = vars(args).copy()
    params["root"] = os.path.dirname(os.path.abspath(__file__))
    params["data_dirs"] = [os.path.join(params["root"], c) for c in args.cp.split(",")]
    params["only_inference"] = False
    params["save_polygon"] = False
    params["cache"] = None
    params["allow_cpu"] = on_cpu  # lifts the "No GPU available" check of inference_main
    params, models, augmenter, color_aug_fn = get_inference_setup(params)

    # The post-processing thresholds are stored under "lizard" (mPQ-optimised) and "f1"
    # in liz_test_param_dict.json; accept "mpq" as an alias of "lizard" if needed.
    with open(os.path.join(params["data_dirs"][0], "liz_test_param_dict.json")) as f:
        available = json.load(f)
    if f"best_fg_{params['metric']}" not in available:
        fallback = "lizard" if params["metric"] == "mpq" else "f1"
        print(f"no thresholds for metric '{params['metric']}', using '{fallback}'")
        params["metric"] = fallback
    args.metric = params["metric"]

    metrics = SegMetrics()
    per_image = []
    n_relabelled = 0
    t0 = timer()

    for k, name in enumerate(names, 1):
        img_path = os.path.join(args.images_dir, name + ".png")
        params["p"] = img_path
        params["ext"] = ".png"
        params["input_type"] = "img"
        # per-image output: <output_root>/raw/<name>/  (pinst_pp.zip, class_inst.json)
        params["output_root"] = os.path.join(args.output_root, "raw")

        params, z = inference_main(params, models, augmenter, color_aug_fn)
        if not os.path.exists(os.path.join(params["output_dir"], "pinst_pp.zip")):
            z_pp = post_process_main(params, z)
            if not args.keep_raw:
                for suffix in ("_inst.zip", "_cls.zip"):
                    try:
                        os.remove(params["model_out_p"] + suffix)
                    except FileNotFoundError:
                        pass
            z_pp.store.close()

        pred_sem, pred_classes, n_mit = load_prediction(params["output_dir"])
        gt_sem, gt_classes = load_gt_semantic(
            os.path.join(args.labels_dir, name + ".mat")
        )
        n_relabelled += n_mit

        metrics.update(pred_sem, gt_sem)
        cv2.imwrite(os.path.join(pred_dir, name + ".png"), pred_sem)
        cv2.imwrite(os.path.join(color_dir, name + ".png"), PALETTE_BGR[pred_sem])

        row = {"Image": name}
        for c in KEEP_CLASSES:
            row[f"n_gt_{CLASS_NAMES[c]}"] = int((gt_classes == c).sum())
            n_pred = int((pred_classes == c).sum())
            if c == EPITHELIAL:
                n_pred += n_mit
            row[f"n_pred_{CLASS_NAMES[c]}"] = n_pred
        per_image.append(row)
        print(f"[{k}/{len(names)}] {name}  ({timer() - t0:.0f}s)")

    # ---- results
    df = metrics.compute()
    df.to_csv(os.path.join(args.output_root, "metrics_per_class.csv"), index=False)
    pd.DataFrame(per_image).to_csv(
        os.path.join(args.output_root, "nuclei_counts_per_image.csv"), index=False
    )
    with open(os.path.join(args.output_root, "run_info.json"), "w") as f:
        json.dump(
            {
                "model": args.cp,
                "n_images": len(names),
                "tta": args.tta,
                "overlap": args.overlap,
                "tile_size": args.tile_size,
                "metric_for_postprocessing": args.metric,
                "mitosis_instances_relabelled_to_epithelial": n_relabelled,
            },
            f,
            indent=2,
        )

    print("\n--- Per-class pixel metrics (accumulated over all images) ---")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nMitosis instances relabelled as Epithelial: {n_relabelled}")
    print("Results in:", args.output_root)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    torch.backends.cudnn.benchmark = True
    LIZ = "path_to_lizard_dataset"
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", default=f"{LIZ}/Images")
    p.add_argument("--labels_dir", default=f"{LIZ}/Labels")
    p.add_argument("--info_csv", default=f"{LIZ}/info.csv")
    p.add_argument("--prefix", default="glas_", help="keep the rows of info.csv whose Filename starts with this")
    p.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    p.add_argument("--output_root", default="output_path")
    p.add_argument("--cp", default="lizard_convnextv2_large", help="checkpoint folder (downloaded if missing)")
    p.add_argument("--metric", default="f1", help="metric the post-processing thresholds were optimised for: mpq | f1")
    p.add_argument("--tta", type=int, default=4, help="test time augmentation views (4 = default of HoVer-NeXt, 16 = value of the training config; cost grows linearly)")
    p.add_argument("--batch_size", type=int, default=12, help="a 512 x 512 image gives 12 windows of 256 x 256")
    p.add_argument("--tile_size", type=int, default=256, help="network window, models are trained on 256 x 256")
    p.add_argument("--overlap", type=float, default=0.96875, help="stride fraction between windows (default of HoVer-NeXt at 0.5 um/px)")
    p.add_argument("--inf_workers", type=int, default=4)
    p.add_argument("--inf_writers", type=int, default=2)
    p.add_argument("--pp_tiling", type=int, default=1, help="unused for single images")
    p.add_argument("--pp_overlap", type=int, default=256, help="unused for single images")
    p.add_argument("--pp_workers", type=int, default=2)
    p.add_argument("--keep_raw", action="store_true", help="keep the raw network outputs")
    main(p.parse_args())
