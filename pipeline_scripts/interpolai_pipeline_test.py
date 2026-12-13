"""
Effect of the artifact pipeline on a tissue segmentation model (InterpolAI test set).

1. Base model: segmentation model trained on the InterpolAI training set (8 tissue classes).
2. Without pipeline: the base model segments the original test tiles.
3. With pipeline: each 512x512 crop goes through the artifact detector; if it is flagged, the
   artifact segmentation model finds the artifact pixels (max prob of classes 1-5 > threshold),
   which are painted white (230), as in mask_artifact_testset.py. The base model then segments
   the painted tile.

InterpolAI test masks: raw 1-8 = tissue classes (same as training), raw 9 = folds (artifacts,
not in the training set). Two evaluation protocols:
  A) fold -> Background : tissue predicted on top of a fold counts as an error
  B) fold ignored       : only the pixels with a real tissue label are evaluated
Metrics exclude the background class (Black, white and noise), as in training.

Tiles are 1000x1000: every model runs on the 4 corner crops of 512x512 (tl, tr, bl, br, the
same crops used in validation) and the probabilities are averaged where the crops overlap.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models import classification_model_selector, segmentation_model_selector  # noqa: E402

BASE = "/media/general_storage6/jsmstorage/artifact_detection"
TEST_DIR = f"{BASE}/datasets/JH_interpolAI/test_data"

CLASS_NAMES = ["Islet", "Epithelium", "SmoothMuscle", "Fat", "Acinus", "ECM", "Background", "PanIN"]
NC = 8
BG = 6  # raw 7 "Black, white and noise"
FOLD = 8  # raw 9 (test set only)
CROP = 512
ARTIFACT_CLASSES = [1, 2, 3, 4, 5]  # Fold, DarkSpot, PenMarker, Bubble, OutOfFocus
PAINT_VALUE = 230

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(img_rgb, device):
    x = (img_rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)


def crop_boxes(h, w):
    ys = sorted({0, max(h - CROP, 0)})
    xs = sorted({0, max(w - CROP, 0)})
    return [(y, x) for y in ys for x in xs]


def load_seg(path, device):
    ck = torch.load(path, map_location="cpu")
    net = segmentation_model_selector(ck["model_type"], ck["encoder_name"], encoder_weights=None,
                                      num_classes=ck["num_classes"])
    net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval(), ck


def load_det(path, device):
    ck = torch.load(path, map_location="cpu")
    net = classification_model_selector(ck["model_type"], encoder_name=ck["encoder_name"],
                                        in_channels=3, num_classes=ck["num_classes"])
    net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval(), ck


@torch.no_grad()
def segment_full(net, img, device):
    """Softmax probabilities of the full tile, averaged over the overlapping 512 crops."""
    h, w = img.shape[:2]
    probs = None
    count = torch.zeros(1, h, w, device=device)
    for y, x in crop_boxes(h, w):
        p = torch.softmax(net(to_tensor(img[y:y + CROP, x:x + CROP], device)), 1)[0]
        if probs is None:
            probs = torch.zeros(p.shape[0], h, w, device=device)
        probs[:, y:y + CROP, x:x + CROP] += p
        count[:, y:y + CROP, x:x + CROP] += 1
    return probs / count


@torch.no_grad()
def pipeline_mask(det, art_seg, img, device, det_thr, seg_thr, artifact_classes=ARTIFACT_CLASSES):
    """Artifact pixels found by the pipeline (detector per crop -> artifact segmentation).
    Only the artifact classes in artifact_classes are erased."""
    h, w = img.shape[:2]
    mask = torch.zeros(h, w, dtype=torch.bool, device=device)
    flagged = 0
    for y, x in crop_boxes(h, w):
        t = to_tensor(img[y:y + CROP, x:x + CROP], device)
        if torch.sigmoid(det(t).squeeze()).item() > det_thr:
            flagged += 1
            p = torch.softmax(art_seg(t), 1)[0, list(artifact_classes)].max(0).values
            mask[y:y + CROP, x:x + CROP] |= p > seg_thr
    return mask, flagged


def confusion(gt, pred, valid):
    g, p = gt[valid], pred[valid]
    return torch.bincount(g * NC + p, minlength=NC * NC).reshape(NC, NC).double().cpu()


def metrics(cm):
    tp = cm.diag()
    gt, pr = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dice = (2 * tp / (gt + pr)).numpy()
        prec = (tp / pr).numpy()
        rec = (tp / gt).numpy()
    fg = [i for i in range(NC) if i != BG]
    present = [i for i in fg if gt[i] > 0]  # macro over the classes present in the test GT
    return {
        "accuracy": float(tp[fg].sum() / gt[fg].sum()),  # pixel accuracy on non-background GT
        "dice": float(np.nanmean(dice[present])),
        "precision": float(np.nanmean(prec[present])),
        "recall": float(np.nanmean(rec[present])),
        "dice_per_class": {CLASS_NAMES[i]: float(dice[i]) for i in fg},
        "gt_pixels": {CLASS_NAMES[i]: int(gt[i]) for i in fg},
    }


def main(args):
    device = torch.device(f"cuda:{args.device}")
    base, base_ck = load_seg(args.base_model, device)
    det, _ = load_det(args.detection_model, device)
    art_seg, _ = load_seg(args.artifact_seg_model, device)
    assert base_ck["num_classes"] == NC

    if args.save_dir:
        os.makedirs(f"{args.save_dir}/tiles", exist_ok=True)
        os.makedirs(f"{args.save_dir}/masks", exist_ok=True)

    names = sorted(f for f in os.listdir(f"{TEST_DIR}/tiles") if f.endswith(".png"))
    cms = {(p, v): torch.zeros(NC, NC, dtype=torch.float64)
           for p in ("A", "B", "A_kept", "B_kept") for v in ("without", "with")}
    fold = {"gt": 0, "masked": 0, "tissue_without": 0, "tissue_with": 0}
    masked_total = masked_non_fold_tissue = tissue_total = 0
    crops_total = crops_flagged = tiles_flagged = 0

    for i, name in enumerate(names):
        img = cv2.cvtColor(cv2.imread(f"{TEST_DIR}/tiles/{name}"), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(f"{TEST_DIR}/masks/{name[:-4]}_mask.png", cv2.IMREAD_UNCHANGED)
        gt = torch.from_numpy(raw.astype(np.int64) - 1).to(device)  # 0-7 tissue, 8 = fold

        art_mask, flagged = pipeline_mask(det, art_seg, img, device, args.det_thr, args.seg_thr,
                                          args.artifact_classes)
        if args.oracle:  # upper bound: erase the ground truth folds instead of the detected artifacts
            art_mask = gt == FOLD
        crops_total += len(crop_boxes(*img.shape[:2]))
        crops_flagged += flagged
        tiles_flagged += flagged > 0

        painted = img.copy()
        painted[art_mask.cpu().numpy()] = PAINT_VALUE

        pred_without = segment_full(base, img, device).argmax(0)
        pred_with = segment_full(base, painted, device).argmax(0)

        is_fold = gt == FOLD
        gt_a = torch.where(is_fold, torch.full_like(gt, BG), gt)
        valid = (gt >= 0) & (gt < NC)
        kept = ~art_mask  # pixels not erased by the pipeline
        for v, pred in (("without", pred_without), ("with", pred_with)):
            cms[("A", v)] += confusion(gt_a, pred, valid | is_fold)
            cms[("B", v)] += confusion(gt, pred, valid)
            # Same protocols, ignoring the pixels erased by the pipeline
            cms[("A_kept", v)] += confusion(gt_a, pred, (valid | is_fold) & kept)
            cms[("B_kept", v)] += confusion(gt, pred, valid & kept)

        tissue = valid & (gt != BG)
        fold["gt"] += int(is_fold.sum())
        fold["masked"] += int((art_mask & is_fold).sum())
        fold["tissue_without"] += int((is_fold & (pred_without != BG)).sum())
        fold["tissue_with"] += int((is_fold & (pred_with != BG)).sum())
        masked_total += int(art_mask.sum())
        masked_non_fold_tissue += int((art_mask & tissue).sum())
        tissue_total += int(tissue.sum())

        if args.save_dir:
            cv2.imwrite(f"{args.save_dir}/tiles/{name}", cv2.cvtColor(painted, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f"{args.save_dir}/masks/{name[:-4]}_artifact_pred.png",
                        art_mask.cpu().numpy().astype(np.uint8) * 255)
        print(f"[{i + 1}/{len(names)}] {name}: {flagged}/4 crops flagged, "
              f"{100 * art_mask.float().mean().item():.2f}% of the tile masked", flush=True)

    results = {
        "base_model": args.base_model,
        "detection_model": args.detection_model,
        "artifact_seg_model": args.artifact_seg_model,
        "det_thr": args.det_thr,
        "seg_thr": args.seg_thr,
        "artifact_classes": args.artifact_classes,
        "oracle": args.oracle,
        "tiles": len(names),
        "tiles_flagged": tiles_flagged,
        "crops_flagged": crops_flagged,
        "crops_total": crops_total,
        "fold_pixels": fold["gt"],
        "fold_masked_by_pipeline": fold["masked"] / max(fold["gt"], 1),
        "masked_pixels_that_are_fold": fold["masked"] / max(masked_total, 1),
        "clean_tissue_masked": masked_non_fold_tissue / max(tissue_total, 1),
        "fold_predicted_as_tissue_without": fold["tissue_without"] / max(fold["gt"], 1),
        "fold_predicted_as_tissue_with": fold["tissue_with"] / max(fold["gt"], 1),
    }
    for (p, v), cm in cms.items():
        results[f"{p}_{v}"] = metrics(cm)

    print(json.dumps({k: v for k, v in results.items() if not isinstance(v, dict)}, indent=1))
    tables = [
        ("A", "fold -> Background", [("without", "A_without"), ("with", "A_with")]),
        ("B", "fold ignored", [("without", "B_without"), ("with", "B_with")]),
        # with pipeline, the erased pixels are not evaluated (the pipeline abstains there)
        ("A abstain", "fold -> Background, erased pixels ignored with pipeline",
         [("without", "A_without"), ("with", "A_kept_with")]),
        ("B abstain", "fold ignored, erased pixels ignored with pipeline",
         [("without", "B_without"), ("with", "B_kept_with")]),
        # both evaluated on the same pixels (the ones not erased)
        ("A same px", "fold -> Background, erased pixels ignored in both",
         [("without", "A_kept_without"), ("with", "A_kept_with")]),
        ("B same px", "fold ignored, erased pixels ignored in both",
         [("without", "B_kept_without"), ("with", "B_kept_with")]),
    ]
    for p, label, rows in tables:
        print(f"\nProtocol {p} ({label})")
        print(f"  {'':10s} {'Acc':>7s} {'Dice':>7s} {'Prec':>7s} {'Rec':>7s}   " +
              " ".join(f"{CLASS_NAMES[c][:8]:>8s}" for c in range(NC) if c != BG))
        for v, key in rows:
            m = results[key]
            print(f"  {v:10s} {m['accuracy']:7.4f} {m['dice']:7.4f} {m['precision']:7.4f} {m['recall']:7.4f}   " +
                  " ".join(f"{m['dice_per_class'][CLASS_NAMES[c]]:8.4f}" for c in range(NC) if c != BG))

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default=f"{BASE}/saved_models/baseline_interpolai_models/"
                        "segmentation_interpolai_deeplab_resnet50_dice_ce_loss_seed42.pth")
    parser.add_argument("--detection_model", default=f"{BASE}/saved_models/detection_models/"
                        "binary_classification_artifact_efficientnet_efficientnet-b5_BCE_logits_seed42_binary.pth")
    parser.add_argument("--artifact_seg_model", default=f"{BASE}/saved_models/artifact_segmentation_models/"
                        "segmentation_artifact_efficientunetpp_timm-efficientnet-b4_dice_ce_loss_seed42.pth")
    parser.add_argument("--det_thr", type=float, default=0.5)
    parser.add_argument("--seg_thr", type=float, default=0.86)  # same as mask_artifact_testset.py
    # artifact model classes to erase: 1 Fold, 2 DarkSpot, 3 PenMarker, 4 Bubble, 5 OutOfFocus
    parser.add_argument("--artifact_classes", type=int, nargs="+", default=ARTIFACT_CLASSES)
    parser.add_argument("--oracle", action="store_true", help="erase the GT folds (upper bound)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--save_dir", default=f"{BASE}/datasets/masked_datasets/interpolai_test_masked")
    parser.add_argument("--out", default=f"{BASE}/logs/interpolai_pipeline_test_results.json")
    main(parser.parse_args())
