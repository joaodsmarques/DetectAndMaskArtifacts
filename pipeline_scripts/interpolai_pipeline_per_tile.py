"""
Per-tile version of interpolai_pipeline_test.py: clean vs artifact tiles, with and without the
pipeline, plus a figure of the tile where the pipeline helps the most.

Protocol: fold (raw 9) -> Background, so tissue predicted on top of a fold is an error.
"with pipeline" is reported counting all pixels and ignoring the pixels erased by the pipeline.
"""

import argparse
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from interpolai_pipeline_test import (  # noqa: E402
    BASE, BG, CLASS_NAMES, FOLD, NC, PAINT_VALUE, TEST_DIR,
    confusion, load_det, load_seg, metrics, pipeline_mask, segment_full,
)

COLORS = np.array([(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
                   (145, 30, 180), (200, 200, 200), (70, 240, 240), (255, 0, 255)], dtype=np.uint8)


def colorize(m):
    return COLORS[np.clip(m, 0, len(COLORS) - 1)]


def main(args):
    device = torch.device(f"cuda:{args.device}")
    base, _ = load_seg(args.base_model, device)
    det, _ = load_det(args.detection_model, device)
    art_seg, _ = load_seg(args.artifact_seg_model, device)

    names = sorted(f for f in os.listdir(f"{TEST_DIR}/tiles") if f.endswith(".png"))
    tiles = []
    for i, name in enumerate(names):
        img = cv2.cvtColor(cv2.imread(f"{TEST_DIR}/tiles/{name}"), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(f"{TEST_DIR}/masks/{name[:-4]}_mask.png", cv2.IMREAD_UNCHANGED)
        gt = torch.from_numpy(raw.astype(np.int64) - 1).to(device)
        art_mask, _ = pipeline_mask(det, art_seg, img, device, args.det_thr, args.seg_thr,
                                     args.artifact_classes)
        if args.oracle:  # upper bound: erase the ground truth folds
            art_mask = torch.from_numpy(raw == 9).to(device)
        painted = img.copy()
        painted[art_mask.cpu().numpy()] = PAINT_VALUE
        pred_without = segment_full(base, img, device).argmax(0)
        pred_with = segment_full(base, painted, device).argmax(0)

        is_fold = gt == FOLD
        gt_a = torch.where(is_fold, torch.full_like(gt, BG), gt)
        valid = (gt >= 0) & (gt <= FOLD)
        tiles.append({
            "name": name,
            "fold_frac": float(is_fold.float().mean()),
            "without": confusion(gt_a, pred_without, valid),
            "with": confusion(gt_a, pred_with, valid),
            "with_kept": confusion(gt_a, pred_with, valid & ~art_mask),
            "fold_masked": float((art_mask & is_fold).sum() / max(int(is_fold.sum()), 1)),
        })
        print(f"[{i + 1}/{len(names)}] {name}", flush=True)

    for t in tiles:
        t["dice_without"] = metrics(t["without"])["dice"]
        t["dice_with"] = metrics(t["with"])["dice"]
        t["dice_with_kept"] = metrics(t["with_kept"])["dice"]

    def pooled(group, key):
        return metrics(sum(t[key] for t in group))

    clean = [t for t in tiles if t["fold_frac"] < args.fold_thr]
    art = [t for t in tiles if t["fold_frac"] >= args.fold_thr]
    best = max(art, key=lambda t: t["dice_with"] - t["dice_without"])

    rows = [
        ("Base, test sem artefactos", len(clean), pooled(clean, "without")),
        ("Base, test com artefactos", len(art), pooled(art, "without")),
        ("Base + pipeline (todos os px)", len(art), pooled(art, "with")),
        ("Base + pipeline (ignora apagados)", len(art), pooled(art, "with_kept")),
        (f"Melhor exemplo {best['name']}: base", 1, metrics(best["without"])),
        (f"Melhor exemplo {best['name']}: + pipeline", 1, metrics(best["with"])),
    ]
    print(f"\nclean tiles (fold < {100 * args.fold_thr}%): {len(clean)}, artifact tiles: {len(art)}")
    print(f"best tile {best['name']}: fold {100 * best['fold_frac']:.1f}%, "
          f"{100 * best['fold_masked']:.1f}% of the fold erased by the pipeline")
    hdr = " ".join(f"{CLASS_NAMES[c][:8]:>8s}" for c in range(NC) if c != BG)
    print(f"{'':45s} {'n':>3s} {'Acc':>6s} {'Dice':>6s} {'Prec':>6s} {'Rec':>6s}  {hdr}")
    for label, n, m in rows:
        per = " ".join(f"{m['dice_per_class'][CLASS_NAMES[c]]:8.4f}" for c in range(NC) if c != BG)
        print(f"{label:45s} {n:3d} {m['accuracy']:6.4f} {m['dice']:6.4f} {m['precision']:6.4f} "
              f"{m['recall']:6.4f}  {per}")

    gains = sorted(((t["dice_with"] - t["dice_without"], t["name"], t["fold_frac"]) for t in art), reverse=True)
    print("\nTop 5 tiles by Dice gain:", [(n, round(g, 4), round(100 * f, 1)) for g, n, f in gains[:5]])
    print("Tiles helped / hurt:", sum(g > 0 for g, _, _ in gains), "/", sum(g < 0 for g, _, _ in gains))

    # Figure of the best tile
    name = best["name"]
    img = cv2.cvtColor(cv2.imread(f"{TEST_DIR}/tiles/{name}"), cv2.COLOR_BGR2RGB)
    raw = cv2.imread(f"{TEST_DIR}/masks/{name[:-4]}_mask.png", cv2.IMREAD_UNCHANGED)
    art_mask, _ = pipeline_mask(det, art_seg, img, device, args.det_thr, args.seg_thr,
                                     args.artifact_classes)
    if args.oracle:  # upper bound: erase the ground truth folds
        art_mask = torch.from_numpy(raw == 9).to(device)
    painted = img.copy()
    painted[art_mask.cpu().numpy()] = PAINT_VALUE
    pw = segment_full(base, img, device).argmax(0).cpu().numpy()
    pp = segment_full(base, painted, device).argmax(0).cpu().numpy()
    panels = [
        (img, "Tile (com fold)"),
        (colorize(raw.astype(np.int64) - 1), "Ground truth (magenta = fold)"),
        (colorize(pw), f"Base sem pipeline (Dice {best['dice_without']:.3f})"),
        (painted, "Tile depois da pipeline"),
        (colorize(pp), f"Base com pipeline (Dice {best['dice_with']:.3f})"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(25, 5.6))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i] / 255) for i in range(NC + 1)]
    fig.legend(handles, CLASS_NAMES + ["Fold"], loc="lower center", ncol=NC + 1, fontsize=12)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.savefig(args.figure, dpi=110)
    print(f"Figure saved to {args.figure}")

    with open(args.out, "w") as f:
        json.dump({
            "fold_thr": args.fold_thr,
            "artifact_classes": args.artifact_classes,
            "oracle": args.oracle,
            "rows": [{"label": lab, "n_tiles": n, **{k: v for k, v in m.items()}} for lab, n, m in rows],
            "per_tile": [{k: v for k, v in t.items() if not torch.is_tensor(v)} for t in tiles],
        }, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default=f"{BASE}/saved_models/baseline_interpolai_models/"
                        "segmentation_interpolai_deeplab_resnet50_dice_ce_loss_seed42.pth")
    parser.add_argument("--detection_model", default=f"{BASE}/saved_models/detection_models/"
                        "binary_classification_artifact_efficientnet_efficientnet-b5_BCE_logits_seed42_binary.pth")
    parser.add_argument("--artifact_seg_model", default=f"{BASE}/saved_models/artifact_segmentation_models/"
                        "segmentation_artifact_efficientunetpp_timm-efficientnet-b4_dice_ce_loss_seed42.pth")
    parser.add_argument("--det_thr", type=float, default=0.5)
    parser.add_argument("--seg_thr", type=float, default=0.86)
    # artifact model classes to erase: 1 Fold, 2 DarkSpot, 3 PenMarker, 4 Bubble, 5 OutOfFocus
    parser.add_argument("--artifact_classes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--fold_thr", type=float, default=0.005)  # tile is "with artifacts" above 0.5% fold
    parser.add_argument("--oracle", action="store_true", help="erase the GT folds (upper bound)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--figure", default=f"{BASE}/logs/interpolai_pipeline_best_example.png")
    parser.add_argument("--out", default=f"{BASE}/logs/interpolai_pipeline_per_tile.json")
    main(parser.parse_args())
