"""Add realistic synthetic histology artifacts to Lizard 512x512 patches.

Artifacts (bit value in the artifact mask):
    1  fold         - tissue folded over itself: darker, more saturated band with crease lines
    2  pen          - marker ink (green / blue / black / red), semi-transparent, textured
    4  blur         - out-of-focus region (defocus disk + gaussian), global or partial
    8  bubble       - air bubble under the coverslip: dark refractive rim, hazy interior
    16 dark_spot    - dust / debris / pigment: small dark irregular blobs

Most operations are done in optical-density (OD) space, OD = -log(I/255), where
stacking absorbing layers (double tissue, ink) is additive, as in real slides.

Output (dst):
    Images/<name>.png         patch, with artifacts if any
    Labels/<name>.mat         nuclei labels, copied unchanged
    ArtifactMasks/<name>.png  uint8, bitwise OR of the values above (0 = clean)
    info.csv                  input info.csv + columns has_artifact, artifacts, artifact_origin

Which tiles get which artifact is planned up front (plan_assignments):
  * `--ratio` of the tiles of EACH source dataset (consep/crag/dpath/glas/pannuke) end up with artifacts;
  * tiles listed in NATURAL already contain a real artifact: they are copied unchanged (empty mask,
    artifact_origin=natural) and count towards the ratio and the per-type balance;
  * tiles of the same source image (patient) get different artifacts, except that consecutive tiles
    may share one (`--p_repeat`), as real artifacts often span split tiles;
  * artifact types are balanced globally (least-used type is preferred).

Usage:
    python lizard_add_artifacts.py --src .../Lizard_512_no_artifacts --dst .../Lizard_512_atifacts \
        --ratio 0.7 --seed 0
"""
import argparse
import csv
import shutil
import zlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ARTIFACTS = {"fold": 1, "pen": 2, "blur": 4, "bubble": 8, "dark_spot": 16}
EPS = 1.0


# ----------------------------------------------------------------------------- utils
def to_od(img):
    return -np.log((img.astype(np.float32) + EPS) / (255.0 + EPS))


def from_od(od):
    return np.clip((255.0 + EPS) * np.exp(-od) - EPS, 0, 255).astype(np.uint8)


def smooth_noise(rng, shape, sigma):
    """Smooth noise normalised to [0, 1]."""
    n = rng.standard_normal(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    n -= n.min()
    return n / (n.max() + 1e-8)


def random_curve(rng, H, W, bend=0.25, n_ctrl=4, length=None):
    """Smooth curve. By default it crosses the whole patch; with `length` (px) it is a
    short segment whose centre lies inside the patch."""
    ang = rng.uniform(0, np.pi)
    d = np.array([np.cos(ang), np.sin(ang)])
    c = np.array([W / 2, H / 2]) + rng.uniform(-0.35, 0.35, 2) * [W, H]
    L = 3.0 * max(H, W) if length is None else length  # default: long enough to leave the patch
    t = np.linspace(-0.5, 0.5, n_ctrl)
    normal = np.array([-d[1], d[0]])
    ctrl = c + np.outer(t * L, d) + np.outer(rng.uniform(-bend, bend, n_ctrl) * L * 0.5, normal)
    # Catmull-Rom-ish smoothing via dense linear interp + gaussian smoothing
    tt = np.linspace(0, n_ctrl - 1, 400)
    pts = np.stack([np.interp(tt, np.arange(n_ctrl), ctrl[:, k]) for k in range(2)], 1)
    for k in range(2):
        pts[:, k] = cv2.GaussianBlur(pts[:, k].reshape(-1, 1), (0, 0), 60,
                                     borderType=cv2.BORDER_REPLICATE).ravel()
    return pts, normal


def curve_distance(pts, H, W, pad=600):
    """Distance (px) of each pixel to the polyline."""
    canvas = np.ones((H + 2 * pad, W + 2 * pad), np.uint8)
    p = np.round(pts + pad).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [p], False, 0, 1)
    dist = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
    return dist[pad:pad + H, pad:pad + W]


def curve_side(pts, normal, H, W, pad=600):
    """+1 / -1 for each pixel depending on which side of the curve it lies."""
    far = 5000 * normal
    poly = np.concatenate([pts, [pts[-1] + far, pts[0] + far]]) + pad
    canvas = np.zeros((H + 2 * pad, W + 2 * pad), np.uint8)
    cv2.fillPoly(canvas, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], 1)
    return canvas[pad:pad + H, pad:pad + W].astype(np.float32) * 2 - 1


# ----------------------------------------------------------------------------- artifacts
def add_fold(img, rng):
    H, W = img.shape[:2]
    od = to_od(img)
    pts, normal = random_curve(rng, H, W, bend=rng.uniform(0.05, 0.3), length=rng.uniform(350, 800))
    dist = curve_distance(pts, H, W)
    sgn = 1 if rng.random() < 0.5 else -1
    side = curve_side(pts, normal, H, W)
    width = rng.uniform(10, 28)  # thin-to-small fold
    # irregular far edge of the flap
    edge = width * (0.8 + 0.4 * smooth_noise(rng, (H, W), 40))
    sd = dist * side * sgn  # signed distance, flap on positive side
    flap = (sd > 0) & (sd < edge)
    # crease side is fairly sharp, the free edge of the flap is softer / ragged
    flap_soft = cv2.GaussianBlur(flap.astype(np.float32), (0, 0), rng.uniform(1.5, 3.0))
    far_fade = np.clip((edge - sd) / rng.uniform(4, 12), 0, 1)
    flap_soft = flap_soft * np.where(sd > 0, far_fade, 1)

    # the folded-over tissue: mirror of the neighbouring tissue, slightly out of focus
    shift = normal * width * rng.uniform(0.8, 1.6) * sgn
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    flip = cv2.flip(od, int(rng.integers(0, 2)))
    other = cv2.warpAffine(flip, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    other = cv2.GaussianBlur(other, (0, 0), rng.uniform(1.0, 2.5))
    alpha = rng.uniform(0.6, 1.0)
    extra = alpha * other + rng.uniform(0.05, 0.15)  # extra layer + mounting/thickness haze
    # slightly more eosin/haematoxylin saturation in double layers
    od_f = od + flap_soft[..., None] * extra * np.array([1.0, 1.1, 0.9], np.float32)

    # crease lines: thin dark lines at the fold edge and at the far edge
    crease = np.exp(-(sd / rng.uniform(1.5, 3.5)) ** 2) + 0.6 * np.exp(-((sd - edge) / 2.5) ** 2)
    crease *= (0.5 + 0.5 * smooth_noise(rng, (H, W), 15))
    od_f += crease[..., None] * rng.uniform(0.25, 0.6) * np.array([0.9, 1.1, 0.8], np.float32)

    mask = (flap_soft > 0.5) | (crease > 0.3)
    return from_od(od_f), mask


INKS = {  # transmittance of one ink layer (R, G, B); saturated marker colours
    "green": (0.10, 0.50, 0.42),  # teal-green, the most common slide marker
    "blue": (0.15, 0.25, 0.65),
}
INK_P = [0.6, 0.4]


def _pen_stroke(rng, H, W):
    """Ink density map of one marker stroke (narrow, dense, slightly ragged edges)."""
    width = rng.uniform(8, 26)
    pts, _ = random_curve(rng, H, W, bend=rng.uniform(0.05, 0.3), length=rng.uniform(350, 800))
    dist = curve_distance(pts, H, W)
    wobble = width * 0.08 * (smooth_noise(rng, (H, W), 25) - 0.5) + 3 * (smooth_noise(rng, (H, W), 2) - 0.5)
    inside = np.clip((width / 2 + wobble - dist) / rng.uniform(1.0, 3.0), 0, 1)
    # slight bleeding of ink into the tissue just outside the stroke
    bleed = np.exp(-np.clip(dist - width / 2, 0, None) / rng.uniform(2, 6)) * 0.25
    dens = 0.75 + 0.25 * smooth_noise(rng, (H, W), rng.uniform(6, 20))  # mild mottling
    dens *= 0.9 + 0.2 * smooth_noise(rng, (H, W), 1.2)  # fine grain
    a = np.maximum(inside * dens, bleed * (1 - inside))
    return a * rng.uniform(0.8, 1.6)


def _pen_smear(rng, H, W):
    """Small diffuse, out-of-focus ink touch (a dab of the marker)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H
    r = rng.uniform(25, 60)
    asp, th = rng.uniform(0.5, 1.0), rng.uniform(0, np.pi)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(th) + dy * np.sin(th)
    v = (-dx * np.sin(th) + dy * np.cos(th)) / asp
    rho = np.sqrt(u ** 2 + v ** 2) * (1 + 0.15 * (smooth_noise(rng, (H, W), 12) - 0.5))
    a = np.clip((r - rho) / rng.uniform(8, 18), 0, 1)
    a *= 0.75 + 0.25 * smooth_noise(rng, (H, W), 10)
    return a * rng.uniform(0.5, 1.0)


def add_pen(img, rng):
    H, W = img.shape[:2]
    od = to_od(img)
    color = rng.choice(list(INKS), p=INK_P)
    ink_od = -np.log(np.array(INKS[color], np.float32))
    if rng.random() < 0.85:
        a = _pen_stroke(rng, H, W)
        if rng.random() < 0.15:  # a second pass of the same pen
            a = np.maximum(a, _pen_stroke(rng, H, W))
    else:
        a = _pen_smear(rng, H, W)
    od_f = od + a[..., None] * ink_od
    return from_od(od_f), a > 0.15


def disk_kernel(r):
    k = np.zeros((2 * int(np.ceil(r)) + 1,) * 2, np.float32)
    c = k.shape[0] // 2
    cv2.circle(k, (c, c), int(round(r)), 1, -1, lineType=cv2.LINE_AA)
    return k / k.sum()


def add_blur(img, rng):
    H, W = img.shape[:2]
    r = rng.uniform(2.5, 7)
    blurred = cv2.filter2D(img.astype(np.float32), -1, disk_kernel(r), borderType=cv2.BORDER_REFLECT)
    blurred = cv2.GaussianBlur(blurred, (0, 0), r * 0.35)
    # defocus also lowers contrast slightly
    mean = blurred.mean((0, 1), keepdims=True)
    blurred = mean + (blurred - mean) * rng.uniform(0.85, 1.0)
    # only a local region is out of focus (uneven tissue thickness / local lift): an irregular blob
    # covering ~5-35% of the tile, with a soft edge
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s = np.sqrt(rng.uniform(0.05, 0.35) * H * W / np.pi)  # radius of an equivalent disc
    cx, cy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
    asp, th = rng.uniform(0.5, 1.0), rng.uniform(0, np.pi)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(th) + dy * np.sin(th)
    v = (-dx * np.sin(th) + dy * np.cos(th)) / asp
    d = np.sqrt(u ** 2 + v ** 2) / s * (1 + 0.35 * (smooth_noise(rng, (H, W), s * 0.5) - 0.5))
    m = np.clip((1.0 - d) / 0.35, 0, 1).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 6)
    out = img * (1 - m[..., None]) + blurred * m[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), m > 0.5


def add_bubble(img, rng):
    H, W = img.shape[:2]
    out = img.astype(np.float32)
    mask_all = np.zeros((H, W), bool)
    n = 1  # a single bubble per image
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    big = rng.random() < 0.7  # mostly large bubbles, sometimes a small one
    for _ in range(n):
        R = rng.uniform(80, 300) if big else rng.uniform(15, 90)
        # centre may lie outside the tile (bubble cut by the border) but at least ~40% of the radius stays visible
        cx, cy = rng.uniform(-0.6 * R, W + 0.6 * R), rng.uniform(-0.6 * R, H + 0.6 * R)
        ecc = rng.uniform(0.6, 1.0)
        th = rng.uniform(0, np.pi)
        dx, dy = xx - cx, yy - cy
        u = dx * np.cos(th) + dy * np.sin(th)
        v = (-dx * np.sin(th) + dy * np.cos(th)) / ecc
        rho = np.sqrt(u ** 2 + v ** 2)
        phi = np.arctan2(v, u)
        # irregular outline: several low-frequency harmonics + a few lobes (bubbles are never perfect circles)
        wob = sum(rng.uniform(0.02, 0.07) / (k ** 0.5) * np.sin(k * phi + rng.uniform(0, 6.3)) for k in (2, 3, 4, 5, 7))
        rr = R * (1 + wob)
        sd = rr - rho  # >0 inside
        inside = np.clip(sd / 1.5, 0, 1)
        # interior: no mounting medium -> hazy, lower contrast, slightly grey, a bit lighter
        haze = cv2.GaussianBlur(out, (0, 0), 1.2)
        haze = 0.75 * haze + 0.25 * rng.uniform(200, 235)
        out = out * (1 - inside[..., None]) + haze * inside[..., None]
        # thick dark refractive rim inside the edge + thin bright line + faint outer shadow
        t = max(3, R * rng.uniform(0.04, 0.09))
        # rim thickness varies around the bubble (oblique illumination / refraction)
        t = t * (1 + 0.45 * np.cos(phi - rng.uniform(0, 2 * np.pi)))
        rim = np.exp(-((sd - t * 0.6) / (t * 0.55)) ** 2)
        bright = np.exp(-((sd - t * 1.6) / 1.2) ** 2) * 0.5
        shadow = np.exp(-((sd + 2) / 3) ** 2) * 0.3
        # rim darkness also varies around the bubble (parts of the edge nearly vanish)
        rim_mod = 0.65 + 0.35 * np.sin(2 * phi + rng.uniform(0, 6.3)) * np.cos(phi + rng.uniform(0, 6.3))
        dark = np.clip(rim + shadow, 0, 1) * rng.uniform(0.45, 0.75) * np.clip(rim_mod + 0.2, 0.3, 1.1)
        out = out * (1 - dark[..., None]) + 40 * dark[..., None]
        out = out + bright[..., None] * (255 - out) * 0.6
        mask_all |= sd > -3
    return np.clip(out, 0, 255).astype(np.uint8), mask_all


def _smudges(rng, H, W):
    """Out-of-focus dark smudges (dust / dirt on the coverslip): soft, cloud-like, grey-purple."""
    acc = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    n = 1  # exactly one smudge per image
    for _ in range(n):
        s = rng.uniform(18, 60)  # size of the smudge (std of envelope, px)
        cx, cy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
        asp, th = rng.uniform(0.45, 1.0), rng.uniform(0, np.pi)
        dx, dy = xx - cx, yy - cy
        u = dx * np.cos(th) + dy * np.sin(th)
        v = (-dx * np.sin(th) + dy * np.cos(th)) / asp
        env = np.exp(-(u ** 2 + v ** 2) / (2 * s ** 2))
        # multi-scale noise -> irregular, cloudy body with darker cores
        nz = 0.5 * smooth_noise(rng, (H, W), s * 0.35) + 0.3 * smooth_noise(rng, (H, W), s * 0.12) \
            + 0.2 * smooth_noise(rng, (H, W), 3)
        body = np.clip((env * (0.4 + nz) - 0.25) / 0.45, 0, 1)
        body = cv2.GaussianBlur(body, (0, 0), rng.uniform(3, 10))  # out of focus
        dens = rng.uniform(0.2, 0.5)  # light / medium, never black
        # greyish with a purple / brownish cast
        tint = np.array([1.0, 1.15, 0.95], np.float32) if rng.random() < 0.6 \
            else np.array([0.85, 1.0, 1.15], np.float32)
        acc = np.maximum(acc, body[..., None] * dens * tint)
    return acc


def add_dark_spots(img, rng):
    H, W = img.shape[:2]
    od = to_od(img)
    acc = _smudges(rng, H, W)
    od_f = od + acc
    return from_od(od_f), acc.max(-1) > 0.2


def _specks(rng, H, W):
    """A few small dark debris particles / fibres (in focus)."""
    acc = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grain = smooth_noise(rng, (H, W), 2.0)  # shared fine noise -> ragged particle outlines
    n_particles = int(rng.choice([1, 2, 3, 5]))
    clustered = rng.random() < 0.5
    ccx, ccy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
    for _ in range(n_particles):
        kind = rng.choice(["debris", "dust", "fiber"], p=[0.6, 0.3, 0.1])
        if clustered:
            cx, cy = ccx + rng.normal(0, 60), ccy + rng.normal(0, 60)
        else:
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        layer = np.zeros((H, W), np.float32)
        if kind == "fiber":
            # thin curved fibre (lint) lying on the slide
            L = rng.uniform(40, 200)
            ang = rng.uniform(0, np.pi)
            t = np.linspace(-0.5, 0.5, 50)
            curv = rng.uniform(-0.6, 0.6)
            px = cx + L * t * np.cos(ang) - curv * L * t ** 2 * np.sin(ang)
            py = cy + L * t * np.sin(ang) + curv * L * t ** 2 * np.cos(ang)
            pts = np.stack([px, py], 1).round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(layer, [pts], False, 1.0, int(rng.integers(1, 4)), cv2.LINE_AA)
            layer = cv2.GaussianBlur(layer, (0, 0), 0.8)
            dens = rng.uniform(0.3, 0.7)
        else:
            # irregular particle: anisotropic envelope cut by noise
            s = rng.uniform(3, 10) if rng.random() < 0.65 else rng.uniform(10, 28)
            asp = rng.uniform(0.4, 1.0)
            th = rng.uniform(0, np.pi)
            dx, dy = xx - cx, yy - cy
            u = dx * np.cos(th) + dy * np.sin(th)
            v = (-dx * np.sin(th) + dy * np.cos(th)) / asp
            env = np.exp(-(u ** 2 + v ** 2) / (2 * s ** 2))
            layer = np.clip((env * (0.5 + grain) - 0.55) / 0.12, 0, 1)
            if kind == "dust":
                # out of the focal plane (on the coverslip): soft grey disc
                layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(2.0, 5.0))
                dens = rng.uniform(0.15, 0.5)
            else:
                layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.4, 1.0))
                dens = rng.uniform(0.4, 1.1)
                # dense debris has internal texture
                layer *= 0.75 + 0.25 * smooth_noise(rng, (H, W), 1.5)
        # colour: black-grey or brown (formalin pigment / debris)
        tint = np.array([1.0, 1.0, 1.0], np.float32) if rng.random() < 0.6 \
            else np.array([0.75, 1.0, 1.3], np.float32)
        acc = np.maximum(acc, layer[..., None] * dens * tint)
    return acc


FUNCS = {"fold": add_fold, "pen": add_pen, "blur": add_blur, "bubble": add_bubble, "dark_spot": add_dark_spots}
# order in which artifacts are applied when combined (physical layering)
ORDER = ["fold", "dark_spot", "bubble", "pen", "blur"]


# Tiles that already contain a real artifact: never modified.
NATURAL = {
    "crag_5_1": "dark_spot", "crag_5_2": "dark_spot", "crag_10_3": "blur", "crag_10_6": "blur",
    "crag_26_3": "pen", "crag_26_6": "pen", "crag_26_7": "pen", "crag_44_3": "blur",
    "crag_55_2": "dark_spot", "crag_55_3": "dark_spot", "crag_62_3": "fold", "crag_62_4": "fold",
    "crag_63_7": "dark_spot", "dpath_13_8": "dark_spot", "dpath_13_9": "dark_spot",
    "dpath_13_13": "dark_spot", "dpath_13_14": "dark_spot",
    "dpath_27_0": "bubble", "dpath_27_1": "bubble", "dpath_27_10": "bubble", "dpath_27_11": "bubble",
    "dpath_27_14": "bubble", "dpath_27_15": "bubble", "dpath_62_10": "blur", "dpath_62_14": "blur",
    "glas_23_1": "blur", "glas_23_3": "blur", "glas_48_0": "blur", "glas_48_2": "blur",
    "pannuke_10_0": "fold", "pannuke_16_0": "fold", "pannuke_25_0": "pen", "pannuke_27_0": "pen",
}


def plan_assignments(rows, ratio, max_types, p_repeat, p_second, seed):
    """Return {tile name: [artifact types]} for the synthetic artifacts to add."""
    rng = np.random.default_rng(seed)
    counts = {a: 0 for a in ARTIFACTS}
    for t in NATURAL.values():
        counts[t] += 1
    by_ds, by_src = {}, {}
    for r in rows:
        by_ds.setdefault(r["Filename"].split("_")[0], []).append(r["Filename"])
        by_src.setdefault(r["Source_image"], []).append(r["Filename"])

    # 1) which tiles get an artifact: `ratio` per source dataset, natural ones included
    chosen = set()
    for ds, names in sorted(by_ds.items()):
        nat = [n for n in names if n in NATURAL]
        free = [n for n in names if n not in NATURAL]
        k = max(0, round(ratio * len(names)) - len(nat))
        chosen |= set(rng.choice(free, size=min(k, len(free)), replace=False).tolist())

    def pick(exclude, prefer_new):
        """Least-used type (random tie-break), preferring types not yet used in this patient."""
        cands = [a for a in ARTIFACTS if a not in exclude]
        fresh = [a for a in cands if a not in prefer_new]
        cands = fresh or cands
        return min(cands, key=lambda a: counts[a] + rng.uniform(0, 3))

    # 2) which artifact(s): patient by patient, tiles in index order
    plan = {}
    srcs = sorted(by_src)
    rng.shuffle(srcs)
    for src in srcs:
        tiles = sorted(by_src[src], key=lambda n: int(n.rsplit("_", 1)[1]))
        used = {NATURAL[n] for n in tiles if n in NATURAL}
        prev = None  # primary type of the previous tile if it was synthetic-augmented
        for n in tiles:
            if n not in chosen:
                prev = None
                continue
            if prev is not None and rng.random() < p_repeat:
                prim = prev
            else:
                prim = pick(set(), used)
            types = [prim]
            if max_types > 1 and rng.random() < p_second:
                types.append(pick({prim}, used))
            for a in types:
                counts[a] += 1
                used.add(a)
            plan[n] = types
            prev = prim
    return plan


# ----------------------------------------------------------------------------- main
def process(job):
    name, src, dst, seed, types = job
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    img = np.array(Image.open(src / "Images" / f"{name}.png").convert("RGB"))
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for a in [a for a in ORDER if a in types]:
        img, m = FUNCS[a](img, rng)
        mask[m] |= ARTIFACTS[a]
    if types:
        Image.fromarray(img).save(dst / "Images" / f"{name}.png")
    else:  # untouched (clean or natural artifact): byte-identical copy
        shutil.copy2(src / "Images" / f"{name}.png", dst / "Images" / f"{name}.png")
    Image.fromarray(mask).save(dst / "ArtifactMasks" / f"{name}.png")
    shutil.copy2(src / "Labels" / f"{name}.mat", dst / "Labels" / f"{name}.mat")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/ephemeral/hopkins_bgv/datasets/Lizard_512_no_artifacts")
    ap.add_argument("--dst", default="/ephemeral/hopkins_bgv/datasets/Lizard_512_atifacts")
    ap.add_argument("--ratio", type=float, default=0.7, help="fraction of tiles (per dataset) with artifacts, natural ones included")
    ap.add_argument("--max_types", type=int, default=1, help="max artifact types per tile")
    ap.add_argument("--p_second", type=float, default=0.15, help="prob. a tile gets a second artifact type")
    ap.add_argument("--p_repeat", type=float, default=0.35, help="prob. a tile repeats the previous tile's artifact (same patient)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    assert src.resolve() != dst.resolve(), "src and dst must differ"
    for sub in ("Images", "Labels", "ArtifactMasks"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    with open(src / "info.csv") as f:
        rows = list(csv.DictReader(f))
    all_rows = rows
    # info.csv may list tiles whose files were removed: skip them (their rows are kept as-is)
    rows = [r for r in all_rows if (src / "Images" / f"{r['Filename']}.png").exists()]
    print(f"{len(rows)} tiles with files ({len(all_rows) - len(rows)} listed in info.csv without files)")
    missing = set(NATURAL) - {r["Filename"] for r in rows}
    assert not missing, f"natural tiles not found: {missing}"

    plan = plan_assignments(rows, args.ratio, args.max_types, args.p_repeat, args.p_second, args.seed)
    jobs = [(r["Filename"], src, dst, args.seed, plan.get(r["Filename"], [])) for r in rows]
    cv2.setNumThreads(1)
    with Pool(args.workers) as p:
        p.map(process, jobs, chunksize=8)

    for r in all_rows:
        n = r["Filename"]
        if r not in rows:
            r["has_artifact"], r["artifacts"], r["artifact_origin"] = "", "", ""
        elif n in NATURAL:
            r["has_artifact"], r["artifacts"], r["artifact_origin"] = 1, NATURAL[n], "natural"
        elif n in plan:
            r["has_artifact"], r["artifacts"], r["artifact_origin"] = 1, ";".join(a for a in ORDER if a in plan[n]), "synthetic"
        else:
            r["has_artifact"], r["artifacts"], r["artifact_origin"] = 0, "", ""
    with open(dst / "info.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    n = len(rows)
    print(f"{sum(r['has_artifact'] for r in rows)}/{n} tiles with artifacts "
          f"({len(NATURAL)} natural + {len(plan)} synthetic)")
    for a in ARTIFACTS:
        print(f"  {a}: {sum(a in r['artifacts'].split(';') for r in rows)}")


if __name__ == "__main__":
    main()
