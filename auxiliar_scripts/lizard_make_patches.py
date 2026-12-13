"""Split Lizard images (+ labels + overlays) into fixed-size patches.

Tiling: along each axis, tiles start every `stride` px; the last tile is shifted
so it ends exactly at the image border (small overlap instead of padding).
If an image's shorter side is smaller than the patch size, the whole image is
upscaled (aspect ratio kept) so that side equals the patch size
(image/overlay: bicubic, inst_map: nearest neighbour). The factor is stored as `scale`.
Upscaled images then yield a single centred size x size crop (no tiling).

Labels are re-derived per patch from the cropped inst_map so they stay consistent
with the original .mat format:
    inst_map (H, W) int32, instance ids relabelled 1..N
    id       (N, 1) int32
    class    (N, 1) uint8   (taken from the original nucleus class)
    bbox     (N, 4) int32   (y1, y2, x1, x2) within the patch, y2/x2 exclusive
    centroid (N, 2) float64 (x, y) within the patch
Nuclei cut by the patch border are kept (only their visible part).
Extra fields per patch: orig_id (original instance id), and patch metadata.

Usage:
    python lizard_make_patches.py --src /ephemeral/hopkins_bgv/datasets/Lizard \
        --dst /ephemeral/hopkins_bgv/datasets/Lizard_512 --size 512
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image
from scipy import ndimage


def tile_starts(length, size, stride):
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


def upscale_min_side(img, inst, ov, size):
    """If the shorter side is < size, upscale everything (keeping aspect ratio)
    so the shorter side equals `size`. Image/overlay: bicubic; inst_map: nearest."""
    H, W = inst.shape
    if min(H, W) >= size:
        return img, inst, ov, 1.0
    scale = size / min(H, W)
    newH = size if H <= W else int(round(H * scale))
    newW = size if W < H else int(round(W * scale))
    if H == W:
        newH = newW = size
    img = np.array(Image.fromarray(img).resize((newW, newH), Image.BICUBIC))
    inst = np.array(Image.fromarray(inst.astype(np.int32), mode="I").resize((newW, newH), Image.NEAREST)).astype(np.int32)
    if ov is not None:
        ov = np.array(Image.fromarray(ov).resize((newW, newH), Image.BICUBIC))
    return img, inst, ov, scale


def patch_labels(inst, orig_ids, orig_classes):
    """Relabel a cropped inst_map and rebuild id/class/bbox/centroid."""
    present = np.unique(inst)
    present = present[present != 0]
    new_inst = np.zeros_like(inst, dtype=np.int32)
    id_to_class = dict(zip(orig_ids.tolist(), orig_classes.tolist()))

    n = len(present)
    ids = np.arange(1, n + 1, dtype=np.int32).reshape(-1, 1)
    classes = np.zeros((n, 1), dtype=np.uint8)
    bboxs = np.zeros((n, 4), dtype=np.int32)
    centroids = np.zeros((n, 2), dtype=np.float64)

    if n:
        # map original ids -> 1..N
        lut = np.zeros(int(inst.max()) + 1, dtype=np.int32)
        lut[present] = np.arange(1, n + 1)
        new_inst = lut[inst]
        slices = ndimage.find_objects(new_inst)
        coms = ndimage.center_of_mass(np.ones_like(new_inst), new_inst, range(1, n + 1))
        for k, oid in enumerate(present):
            classes[k, 0] = id_to_class[int(oid)]
            sy, sx = slices[k]
            bboxs[k] = [sy.start, sy.stop, sx.start, sx.stop]
            cy, cx = coms[k]
            centroids[k] = [cx, cy]
    return new_inst, ids, classes, bboxs, centroids, present.astype(np.int32).reshape(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/ephemeral/hopkins_bgv/datasets/Lizard")
    ap.add_argument("--dst", default="/ephemeral/hopkins_bgv/datasets/Lizard_512")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--stride", type=int, default=None, help="default = size (no overlap except at border)")
    args = ap.parse_args()
    size, stride = args.size, args.stride or args.size

    src, dst = Path(args.src), Path(args.dst)
    for sub in ("Images", "Labels", "Overlay"):
        (dst / sub).mkdir(parents=True, exist_ok=True)

    info = {}
    info_csv = src / "Labels" / "info.csv"
    if info_csv.exists():
        with open(info_csv) as f:
            for row in csv.DictReader(f):
                info[row["Filename"]] = row

    rows = []
    for img_path in sorted((src / "Images").glob("*.png")):
        name = img_path.stem
        img = np.array(Image.open(img_path).convert("RGB"))
        lab = sio.loadmat(src / "Labels" / "Labels" / f"{name}.mat")
        inst = lab["inst_map"].astype(np.int32)
        assert inst.shape == img.shape[:2], f"{name}: label/image shape mismatch"
        orig_ids = np.squeeze(lab["id"], axis=1)
        orig_classes = np.squeeze(lab["class"], axis=1)

        ov_path = src / "Overlay" / f"{name}.jpg"
        ov = np.array(Image.open(ov_path).convert("RGB")) if ov_path.exists() else None

        H0, W0 = inst.shape
        img, inst, ov, scale = upscale_min_side(img, inst, ov, size)
        H, W = inst.shape
        if scale != 1.0:
            # upscaled images -> a single centred size x size crop
            ys_list, xs_list = [(H - size) // 2], [(W - size) // 2]
        else:
            ys_list, xs_list = tile_starts(H, size, stride), tile_starts(W, size, stride)
        patch_idx = 0
        for y in ys_list:
            for x in xs_list:
                ys, xs = slice(y, y + size), slice(x, x + size)
                # consecutive index per source image (row-major); position kept in info.csv / offset_yx
                pname = f"{name}_{patch_idx}"
                patch_idx += 1
                p_img = img[ys, xs]
                p_inst = inst[ys, xs]
                assert p_inst.shape == (size, size)

                new_inst, ids, cls, bb, cen, oid = patch_labels(p_inst, orig_ids, orig_classes)
                Image.fromarray(p_img).save(dst / "Images" / f"{pname}.png")
                sio.savemat(
                    dst / "Labels" / f"{pname}.mat",
                    {"inst_map": new_inst, "id": ids, "class": cls, "bbox": bb,
                     "centroid": cen, "orig_id": oid,
                     "source": name,
                     # offset is in the (possibly upscaled) image; divide by scale for original coords
                     "offset_yx": np.array([y, x], dtype=np.int32),
                     "scale": np.float64(scale)},
                    do_compression=True,
                )
                if ov is not None:
                    Image.fromarray(ov[ys, xs]).save(dst / "Overlay" / f"{pname}.jpg", quality=95)

                meta = info.get(name, {})
                rows.append({"Filename": pname, "Source_image": name,
                             "Source": meta.get("Source", ""), "Split": meta.get("Split", ""),
                             "y": y, "x": x, "scale": round(scale, 6),
                             "n_nuclei": len(ids)})
        print(f"{name}: {W0}x{H0} -> {W}x{H}" if scale != 1.0 else f"{name}: {W}x{H}")

    with open(dst / "info.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Done: {len(rows)} patches -> {dst}")


if __name__ == "__main__":
    main()
