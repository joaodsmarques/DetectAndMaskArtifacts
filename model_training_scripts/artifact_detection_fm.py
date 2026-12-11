"""
UNI2-h / Virchow2 version of artifact_detection.py (same structure, different backbone).

Everything except the model is the same as in artifact_detection.py, so the results of
both scripts can be compared directly:
  - same dataset, augmentations, train / validation split (GroupShuffleSplit for the
    target dataset) and 512 x 512 validation crops
  - same metrics: per-class pixel accuracy (recall), precision, Dice (F1) and HD95,
    accumulated over the whole validation set and macro averaged without the
    background class (classification: accuracy, precision, recall, AUC, F1)
  - same best-epoch selection (macro Dice without background / AUC / macro AUC);
    the saved model holds the weights of the best epoch
  - same run_training() function and command line, so a launcher can call it

The backbone is chosen with --backbone (see BACKBONES):
  - "uni2h":    UNI2-h image encoder (MahmoodLab/UNI2-h): pathology ViT-H/14 with 8
                register tokens, 24 blocks and 1536-dim tokens, pretrained with DINOv2.
  - "virchow2": Virchow2 image encoder (paige-ai/Virchow2): pathology ViT-H/14 with 4
                register tokens, 32 blocks and 1280-dim tokens, pretrained with DINOv2.

What changes with respect to artifact_detection.py:
  - The model is the chosen ViT encoder, with
      * a classification head (binary / multilabel), or
      * a segmentation decoder (--decoder), both with an optional full-resolution
        RGB skip stem:
          - "upernet": ViTDet simple feature pyramid (strides ~3.5/7/14/28 from the
            same-resolution ViT maps) + UPerNet (PPM + FPN)
          - "light":   the original light multi-scale upsampling decoder (baseline)
  - The encoder can be frozen, partially unfrozen (last N blocks) or fully fine-tuned,
    with its own (lower) learning rate. AdamW + warmup + cosine schedule.
  - bf16 mixed precision.
  - A few validation tiles (fixed examples and worst tiles) are shown in wandb.
"""

import argparse
import math
import os
import random
import re
import sys
import warnings

# Hugging Face cache for the UNI2-h / Virchow2 weights.
# Must be set BEFORE any library imports huggingface_hub.
os.environ.setdefault(
    "HF_HUB_CACHE", "/media/general_storage6/bgvstorage/.cache/hub"
)

import albumentations as A
import cv2
import lightning as pl
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import wandb
from albumentations.pytorch import ToTensorV2
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from monai.losses import DiceCELoss, DiceLoss, FocalLoss
from monai.metrics import compute_hausdorff_distance
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from torchmetrics import Metric
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MultilabelAccuracy,
    MultilabelAUROC,
    MultilabelF1Score,
    MultilabelPrecision,
    MultilabelRecall,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# UNI2-h and Virchow2 were both trained with the standard ImageNet normalisation
# (the same values artifact_detection.py uses)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Per-backbone settings (architecture of the timm ViT, from each model card / config.json).
# Both backbones were pretrained at 224 (16 x 16 patches of 14 px). Tiles are resized to
# input_size instead: any multiple of 14 works, and the position embeddings are
# interpolated (dynamic_img_size=True). 448 gives a 32 x 32 grid (1024 tokens), which
# costs much more than 224. 504 (36 x 36) keeps nearly all of a 512 px tile (used here).
# Same input_size for both backbones so that the comparison is fair.
BACKBONES = {
    "uni2h": dict(
        repo="MahmoodLab/UNI2-h",
        arch="vit_giant_patch14_224",
        encoder_name="uni2h_vith14",
        input_size=504,
        n_unfrozen_blocks=8,  # 1/3 of the 24 blocks (freeze_mode="partial")
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        timm_kwargs=dict(
            img_size=224,
            patch_size=14,
            depth=24,
            num_heads=24,
            init_values=1e-5,
            embed_dim=1536,
            mlp_ratio=2.66667 * 2,
            num_classes=0,
            no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            reg_tokens=8,
            dynamic_img_size=True,
        ),
    ),
    "virchow2": dict(
        repo="paige-ai/Virchow2",
        arch="vit_huge_patch14_224",
        encoder_name="virchow2_vith14",
        input_size=504,
        n_unfrozen_blocks=11,  # the same fraction (1/3) of the 32 blocks
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        timm_kwargs=dict(
            img_size=224,
            init_values=1e-5,
            num_classes=0,
            mlp_ratio=5.3375,
            global_pool="",
            reg_tokens=4,
            dynamic_img_size=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
        ),
    ),
}


# Set the same seed for all the generators
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


########################################################################################
# ViT encoder (UNI2-h / Virchow2)
########################################################################################
def load_vit_trunk(backbone, checkpoint_path=None, hf_token=None):
    """
    Loads the pretrained timm ViT of `backbone` (the whole model is the image encoder).
    checkpoint_path=None downloads the weights from the gated Hugging Face repo
    (needs access to it and a token); otherwise it is a local pytorch_model.bin.
    """
    cfg = BACKBONES[backbone]
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    if checkpoint_path is None:
        return timm.create_model(
            f"hf-hub:{cfg['repo']}", pretrained=True, **cfg["timm_kwargs"]
        )

    trunk = timm.create_model(cfg["arch"], pretrained=False, **cfg["timm_kwargs"])
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    trunk.load_state_dict(state_dict, strict=True)
    return trunk


class ViTEncoder(nn.Module):
    """
    Wraps the UNI2-h / Virchow2 ViT trunk and returns patch-token feature maps from
    selected transformer blocks, reshaped to (B, C, h, w).

    Input images of any size are resized to input_size x input_size. Both backbones were
    pretrained at 224, so the position embeddings are interpolated to the larger grid by
    timm (dynamic_img_size=True).
    """

    def __init__(
        self,
        trunk,
        input_size,
        out_indices=(2, 5, 8, 11),
        freeze_mode="frozen",  # "frozen", "partial" or "full"
        n_unfrozen_blocks=4,  # used when freeze_mode == "partial"
        grad_checkpointing=False,
        norm_all_levels=True,  # apply the final LayerNorm to every output level
    ):
        super().__init__()
        self.trunk = trunk
        self.input_size = input_size
        self.out_indices = list(out_indices)
        self.embed_dim = trunk.embed_dim
        self.patch_size = trunk.patch_embed.patch_size[0]  # 14 for both backbones
        assert input_size % self.patch_size == 0, "input_size must be a multiple of 14"
        # CLS token + register tokens (8 for UNI2-h, 4 for Virchow2); always placed
        # before the patch tokens
        self.num_prefix_tokens = getattr(trunk, "num_prefix_tokens", 1)
        self.freeze_mode = freeze_mode
        self.n_unfrozen_blocks = n_unfrozen_blocks
        self.grad_checkpointing = grad_checkpointing
        self.norm_all_levels = norm_all_levels

        # Not needed: we never use the trunk's own classifier / pooling
        self.trunk.head = nn.Identity()

        n_blocks = len(self.trunk.blocks)

        # Freezing
        if freeze_mode == "frozen":
            for p in self.trunk.parameters():
                p.requires_grad = False
        elif freeze_mode == "partial":
            for p in self.trunk.parameters():
                p.requires_grad = False
            for blk in self.trunk.blocks[n_blocks - n_unfrozen_blocks :]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.trunk.norm.parameters():
                p.requires_grad = True
        elif freeze_mode == "full":
            for p in self.trunk.parameters():
                p.requires_grad = True
        else:
            raise ValueError("freeze_mode must be 'frozen', 'partial' or 'full'.")

    @property
    def is_frozen(self):
        return self.freeze_mode == "frozen"

    def train(self, mode=True):
        # Frozen parts of the encoder always stay in eval mode (no dropout / drop-path)
        super().train(mode)
        if self.is_frozen:
            self.trunk.eval()
        elif self.freeze_mode == "partial":
            n_blocks = len(self.trunk.blocks)
            self.trunk.patch_embed.eval()
            for blk in self.trunk.blocks[: n_blocks - self.n_unfrozen_blocks]:
                blk.eval()
        return self

    def _forward_tokens(self, x):
        t = self.trunk
        x = t.patch_embed(x)
        x = t._pos_embed(x)
        x = getattr(t, "patch_drop", nn.Identity())(x)
        x = getattr(t, "norm_pre", nn.Identity())(x)

        features = []
        last = max(self.out_indices)
        for i, blk in enumerate(t.blocks):
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if i in self.out_indices:
                # Raw intermediate tokens have very different scales per block; DINOv2's
                # own segmentation evaluation normalises every level.
                if self.norm_all_levels or i == last:
                    features.append(t.norm(x))
                else:
                    features.append(x)
            if i == last:
                break
        return features

    def forward(self, x):
        """Returns (list of (B, C, h, w) feature maps, list of CLS tokens)."""
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )

        if self.is_frozen:
            with torch.no_grad():
                tokens = self._forward_tokens(x)
        else:
            tokens = self._forward_tokens(x)

        grid = self.input_size // self.patch_size
        maps, cls_tokens = [], []
        for tok in tokens:
            patch = tok[:, self.num_prefix_tokens :]  # (B, N, C)
            if self.num_prefix_tokens > 0:
                cls_tokens.append(tok[:, 0])
            else:
                cls_tokens.append(patch.mean(dim=1))
            B, N, C = patch.shape
            maps.append(patch.transpose(1, 2).reshape(B, C, grid, grid))
        return maps, cls_tokens


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ViTSegmentation(nn.Module):
    """
    ViT encoder + light multi-scale decoder.
    Features from 4 blocks (36 x 36 patches at input_size=504) are projected, fused
    and progressively upsampled x2 four times (36 -> 576), then resized to the input size.

    rgb_skip=True adds a small convolutional stem on the raw (normalised) pixels at the
    full tile resolution. Its features are concatenated with the decoder output before
    the classifier, so thin / sharp-edged classes (pen marker, fold, edge) get pixel-level
    boundaries that the 14 px ViT grid cannot provide.
    """

    def __init__(
        self, encoder: ViTEncoder, num_classes, decoder_dim=256, rgb_skip=False
    ):
        super().__init__()
        self.encoder = encoder
        n_feats = len(encoder.out_indices)

        self.proj = nn.ModuleList(
            [ConvBNReLU(encoder.embed_dim, decoder_dim, k=1) for _ in range(n_feats)]
        )
        self.fuse = ConvBNReLU(decoder_dim * n_feats, decoder_dim)

        chs = [decoder_dim, 128, 64, 32, 32]
        self.up_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    ConvBNReLU(chs[i], chs[i + 1]),
                    ConvBNReLU(chs[i + 1], chs[i + 1]),
                )
                for i in range(4)
            ]
        )
        if rgb_skip:
            skip_ch = 16
            self.rgb_stem = nn.Sequential(
                ConvBNReLU(3, skip_ch), ConvBNReLU(skip_ch, skip_ch)
            )
            self.skip_fuse = nn.Sequential(
                ConvBNReLU(chs[-1] + skip_ch, chs[-1]), ConvBNReLU(chs[-1], chs[-1])
            )
        else:
            self.rgb_stem = None
            self.skip_fuse = None

        self.classifier = nn.Conv2d(chs[-1], num_classes, kernel_size=1)

    def forward(self, x):
        out_size = x.shape[-2:]
        maps, _ = self.encoder(x)
        y = torch.cat([p(m) for p, m in zip(self.proj, maps)], dim=1)
        y = self.fuse(y)
        for up in self.up_blocks:
            y = up(y)
        if self.rgb_stem is not None:
            # bring the decoder features to the full tile size and re-inject the pixels
            if y.shape[-2:] != out_size:
                y = F.interpolate(
                    y, size=out_size, mode="bilinear", align_corners=False
                )
            y = self.skip_fuse(torch.cat([y, self.rgb_stem(x)], dim=1))
        y = self.classifier(y)
        if y.shape[-2:] != out_size:
            y = F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
        return y  # (B, num_classes, H, W)


########################################################################################
# UPerNet decoder for a plain ViT
########################################################################################
def norm2d(ch):
    # GroupNorm: more stable than BatchNorm with batch size 8 + bf16
    return nn.GroupNorm(min(32, ch // 4), ch)


class ConvGNAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
            norm2d(out_ch),
            nn.GELU(),
        )


class SimpleFeaturePyramid(nn.Module):
    """
    ViTDet-style: the 4 ViT maps all have stride 14 (36 x 36 at input_size=504). This turns
    them into strides 3.5, 7, 14, 28 (144, 72, 36, 18 px grids):
      level 0 (UNI2-h block 5,  Virchow2 block 7)  -> deconv x4
      level 1 (UNI2-h block 11, Virchow2 block 15) -> deconv x2
      level 2 (UNI2-h block 17, Virchow2 block 23) -> 1x1 conv
      level 3 (UNI2-h block 23, Virchow2 block 31) -> max-pool /2
    (0-indexed blocks: UNI2-h has 24 blocks, Virchow2 has 32)
    """

    def __init__(self, embed_dim, out_dims=(192, 384, 768, 768)):
        super().__init__()
        d0, d1, d2, d3 = out_dims
        self.ops = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(embed_dim, embed_dim // 2, 2, stride=2),
                    norm2d(embed_dim // 2),
                    nn.GELU(),
                    nn.ConvTranspose2d(embed_dim // 2, d0, 2, stride=2),
                ),
                nn.ConvTranspose2d(embed_dim, d1, 2, stride=2),
                nn.Conv2d(embed_dim, d2, 1),
                nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(embed_dim, d3, 1)),
            ]
        )

    def forward(self, maps):
        return [op(m) for op, m in zip(self.ops, maps)]


class PPM(nn.Module):
    """Pyramid pooling module (PSPNet) on the coarsest level: global context."""

    def __init__(self, in_ch, ch, scales=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                nn.Sequential(nn.AdaptiveAvgPool2d(s), ConvGNAct(in_ch, ch, k=1))
                for s in scales
            ]
        )
        self.bottleneck = ConvGNAct(in_ch + len(scales) * ch, ch)

    def forward(self, x):
        size = x.shape[-2:]
        outs = [x] + [
            F.interpolate(st(x), size=size, mode="bilinear", align_corners=False)
            for st in self.stages
        ]
        return self.bottleneck(torch.cat(outs, dim=1))


class ViTUperNet(nn.Module):
    """
    ViT encoder + simple feature pyramid + UPerNet head (PPM + FPN, all levels fused
    at stride 3.5), then the optional full-resolution RGB skip stem and classifier.
    """

    def __init__(
        self,
        encoder: ViTEncoder,
        num_classes,
        channels=256,
        pyramid_dims=(192, 384, 768, 768),
        rgb_skip=False,
        skip_ch=32,
        dropout=0.1,
    ):
        super().__init__()
        assert len(encoder.out_indices) == 4, "UPerNet needs 4 encoder levels"
        self.encoder = encoder
        self.pyramid = SimpleFeaturePyramid(encoder.embed_dim, pyramid_dims)

        self.ppm = PPM(pyramid_dims[-1], channels)
        self.lateral = nn.ModuleList(
            [ConvGNAct(d, channels, k=1) for d in pyramid_dims[:-1]]
        )
        self.fpn_out = nn.ModuleList(
            [ConvGNAct(channels, channels) for _ in pyramid_dims[:-1]]
        )
        self.fuse = ConvGNAct(4 * channels, channels)
        self.dropout = nn.Dropout2d(dropout)

        if rgb_skip:
            self.rgb_stem = nn.Sequential(
                ConvGNAct(3, skip_ch), ConvGNAct(skip_ch, skip_ch)
            )
            # reduce channels before working at full resolution (512 x 512)
            self.reduce = ConvGNAct(channels, 64, k=1)
            self.skip_fuse = nn.Sequential(
                ConvGNAct(64 + skip_ch, 64), ConvGNAct(64, 64)
            )
            self.classifier = nn.Conv2d(64, num_classes, 1)
        else:
            self.rgb_stem = None
            self.classifier = nn.Conv2d(channels, num_classes, 1)

    def forward(self, x):
        out_size = x.shape[-2:]
        maps, _ = self.encoder(x)
        feats = self.pyramid(maps)  # fine -> coarse

        lat = [l(f) for l, f in zip(self.lateral, feats[:-1])] + [self.ppm(feats[-1])]
        # top-down pathway
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(
                lat[i], size=lat[i - 1].shape[-2:], mode="bilinear", align_corners=False
            )
        outs = [conv(l) for conv, l in zip(self.fpn_out, lat[:-1])] + [lat[-1]]

        size = outs[0].shape[-2:]
        outs = [outs[0]] + [
            F.interpolate(o, size=size, mode="bilinear", align_corners=False)
            for o in outs[1:]
        ]
        y = self.dropout(self.fuse(torch.cat(outs, dim=1)))  # stride 3.5

        if self.rgb_stem is not None:
            y = F.interpolate(
                self.reduce(y), size=out_size, mode="bilinear", align_corners=False
            )
            y = self.skip_fuse(torch.cat([y, self.rgb_stem(x)], dim=1))

        y = self.classifier(y)
        if y.shape[-2:] != out_size:
            y = F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
        return y  # (B, num_classes, H, W)


class ViTClassifier(nn.Module):
    """
    ViT encoder + linear head on [CLS token, mean of patch tokens] of the last block.
    With freeze_mode="frozen" this is a linear probe.
    """

    def __init__(self, encoder: ViTEncoder, num_classes, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        dim = encoder.embed_dim
        self.head = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, num_classes),
        )

    def forward(self, x):
        maps, cls_tokens = self.encoder(x)
        cls_tok = cls_tokens[-1]  # (B, C)
        mean_patch = maps[-1].mean(dim=(2, 3))  # (B, C)
        return self.head(torch.cat([cls_tok, mean_patch], dim=1))  # (B, num_classes)


def vit_model_selector(
    task,
    num_classes,
    backbone="uni2h",  # "uni2h" or "virchow2" (keys of BACKBONES)
    checkpoint_path=None,
    hf_token=None,
    freeze_mode="frozen",
    n_unfrozen_blocks=4,
    grad_checkpointing=False,
    rgb_skip=False,
    decoder="upernet",  # segmentation only: "upernet" or "light"
    norm_all_levels=True,
    trunk=None,  # optional pre-built timm ViT (for testing)
):
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}.")
    if trunk is None:
        trunk = load_vit_trunk(backbone, checkpoint_path, hf_token)

    # Segmentation uses 4 levels (blocks 5, 11, 17, 23 of 24 for UNI2-h; 7, 15, 23, 31
    # of 32 for Virchow2); classification only needs the last block
    depth = len(trunk.blocks)
    if task == "segmentation":
        out_indices = (depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1)
    else:
        out_indices = (depth - 1,)

    encoder = ViTEncoder(
        trunk,
        input_size=BACKBONES[backbone]["input_size"],
        out_indices=out_indices,
        freeze_mode=freeze_mode,
        n_unfrozen_blocks=n_unfrozen_blocks,
        grad_checkpointing=grad_checkpointing,
        norm_all_levels=norm_all_levels,
    )

    if task == "segmentation":
        if decoder == "upernet":
            return ViTUperNet(encoder, num_classes, rgb_skip=rgb_skip)
        if decoder == "light":
            return ViTSegmentation(encoder, num_classes, rgb_skip=rgb_skip)
        raise ValueError("decoder must be 'upernet' or 'light'.")
    return ViTClassifier(encoder, num_classes)


########################################################################################
# Losses and metrics (same as artifact_detection.py)
########################################################################################
class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        # reduction="none" is essential to apply the focal weighting per-element
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets):
        # 1. Compute standard BCE
        bce_loss = self.bce(logits, targets)

        # 2. Compute pt (probability of the correct class)
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)

        # 3. Compute Focal Weighting
        focal_term = (1 - pt) ** self.gamma

        # 4. Optional: Add Alpha balancing
        if self.alpha is not None:
            alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
            focal_term = alpha_weight * focal_term

        loss = focal_term * bce_loss
        return loss.mean()


# Background class index (after the mask remapping) for each dataset.
# It is excluded from the metric statistics (but still used in training).
BACKGROUND_CLASS = {"artifact": 6, "target": 0, "interpolai": 6}

# Used when LitSegModel is built without dataset_type
NUM_CLASSES_TO_DATASET = {7: "artifact", 3: "target", 8: "interpolai"}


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
# Dataset and data module (same as artifact_detection.py)
########################################################################################
class TCGA_Artifact_Detection(Dataset):
    def __init__(
        self,
        df_dataset,
        classes=7,
        mode="training",
        task="segmentation",
        dataset_type="artifact",
        artifact_ratio_threshold=0.005,
        get_names=False,
    ):

        self.database = df_dataset
        self.mode = mode
        self.dataset_type = dataset_type
        self.artifact_ratio_threshold = artifact_ratio_threshold

        self.get_names = get_names

        # Mask fill value (background class) used when padding / rotating
        if self.dataset_type == "artifact" or self.dataset_type == "interpolai":
            fill_value = 7
        else:
            fill_value = 0

        # Training transforms: augmentation + normalization
        self.train_transform = A.Compose(
            [
                # Spatial transformations
                A.OneOf(
                    [
                        A.HorizontalFlip(p=1.0),
                        A.VerticalFlip(p=1.0),
                    ],
                    p=0.5,
                ),
                A.Rotate(limit=90, border_mode=0, fill_mask=fill_value, p=0.7),
                # ensure crop always works
                A.PadIfNeeded(
                    min_height=512, min_width=512, border_mode=0, fill_mask=fill_value
                ),
                A.RandomCrop(height=512, width=512, p=1.0),
                # Color & stain variability
                A.RandomBrightnessContrast(
                    brightness_limit=0.1, contrast_limit=0.1, p=0.3
                ),
                A.OneOf(
                    [
                        A.HueSaturationValue(
                            hue_shift_limit=8,
                            sat_shift_limit=15,
                            val_shift_limit=10,
                            p=0.5,
                        ),
                        A.ColorJitter(
                            brightness=0.1, contrast=0.1, saturation=0.1, p=0.5
                        ),
                        A.RGBShift(10, 10, 10),
                    ],
                    p=0.4,
                ),
                # Normalization with ImageNet values (UNI2-h and Virchow2)
                A.Normalize(
                    mean=IMAGENET_MEAN,
                    std=IMAGENET_STD,
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]
        )

        # Normalize validation images
        self.val_transform = A.Compose(
            [
                A.Normalize(
                    mean=IMAGENET_MEAN,
                    std=IMAGENET_STD,
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]
        )
        # This code requires the following organization for the image / mask pairs
        # Column 0 = mask paths
        # Column 1 = tile paths
        self.mask_path = df_dataset[df_dataset.columns[0]]
        self.tile_path = df_dataset[df_dataset.columns[1]]

        # Number of classes in total on masks
        self.classes = classes

        # Task can be segmentation or classification
        self.task = task

    def transform(self, image, mask):

        # Make sure image and mask are numpy arrays
        image = np.array(image)
        mask = np.array(mask)

        if self.mode == "training":
            augmented = self.train_transform(image=image, mask=mask)
        else:
            augmented = self.val_transform(image=image, mask=mask)

        image = augmented["image"]  # torch tensor CHW float32 normalized
        mask = augmented["mask"]  # torch tensor H×W integer mask (0–255)

        if self.dataset_type == "artifact":
            # Original artifact dataset:
            # raw mask values: 1 to 7
            # model mask values needed: 0 to 6
            # Tissue becomes class 0, background becomes class 6
            mask[mask == 0] = 7
            mask = mask.long() - 1

        elif self.dataset_type == "target":
            # Target dataset:
            # expected raw mask values already:
            # 0 = Background, 1 = Tissue, 2 = Target
            mask = mask.long()

        elif self.dataset_type == "interpolai":
            # Transform classes from 1-8 to 0-7
            mask = mask.long() - 1

        else:
            raise ValueError(
                "dataset_type must be 'artifact', 'target' or 'interpolai'."
            )

        return image, mask

    # Get number of samples of the dataset
    def __len__(self):
        return len(self.mask_path)

    # Get the sample at position idx
    def __getitem__(self, idx):

        image = cv2.imread(self.tile_path[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # cv2 loads in BGR, we need RGB

        mask = cv2.imread(self.mask_path[idx], cv2.IMREAD_GRAYSCALE)

        if self.mode == "validation" and "crop" in self.database.columns:
            crop_type = self.database.iloc[idx]["crop"]

            h, w = image.shape[:2]

            if crop_type == "tl":
                image = image[0:512, 0:512]
                mask = mask[0:512, 0:512]

            elif crop_type == "tr":
                image = image[0:512, w - 512 : w]
                mask = mask[0:512, w - 512 : w]

            elif crop_type == "bl":
                image = image[h - 512 : h, 0:512]
                mask = mask[h - 512 : h, 0:512]

            elif crop_type == "br":
                image = image[h - 512 : h, w - 512 : w]
                mask = mask[h - 512 : h, w - 512 : w]

        # Applies transformations and checks inside if everything is ok
        image, mask = self.transform(image, mask)

        if self.task == "segmentation":
            # If we use this code to mask datasets, we need the names of the files
            if self.get_names == False:
                return image, mask
            else:
                return image, mask, self.tile_path[idx], self.mask_path[idx]

        # task is binary_classification
        # (self.classes is the model output size here: 1 or 5, so the check is on the dataset)
        elif self.task == "binary_classification" and self.dataset_type == "artifact":
            # Check if any artifact classes (1,2,3,4,5) are present
            # mask values after transform are 0-6 (tissue, fold, dark spot, pen marker, edge/bubble, out of focus, background)
            artifact_ratio = ((mask > 0) & (mask < 6)).float().mean()
            label = (
                artifact_ratio > self.artifact_ratio_threshold
            ).long()  # An image counts as having artifacts if more than 0.5% of it is covered by artifacts (default threshold, can be tuned)

            return image, label

        # Check artifact classes above a certain ratio
        elif (
            self.task == "multilabel_classification" and self.dataset_type == "artifact"
        ):
            artifact_classes = torch.tensor([1, 2, 3, 4, 5])

            # Minimum fraction of image that must be covered by the class
            # Example: 0.005 = 0.5% of pixels
            artifact_ratio_threshold = self.artifact_ratio_threshold

            labels = torch.zeros(len(artifact_classes), dtype=torch.float32)

            # For each artifact class, check whether its share of the pixels is above the threshold
            for i, cls in enumerate(artifact_classes):
                class_ratio = (mask == cls).float().mean()

                if class_ratio > artifact_ratio_threshold:
                    labels[i] = 1.0

            return image, labels

        # task is not valid
        else:
            raise ValueError(
                "Invalid task type or task/dataset combination. Choose 'segmentation', 'binary_classification', or 'multilabel_classification' (classification only for dataset_type='artifact')."
            )

    # Get the class names of the dataset, indexed as the model sees them
    # (after the mask remapping done in transform())
    def get_dataset_targets(self):

        if self.dataset_type == "artifact":
            return {
                0: "Tissue",
                1: "Fold",
                2: "Dark Spot and Foreign Object",
                3: "Pen Marker",
                4: "Edge and Air Bubble",
                5: "Out of Focus",
                6: "Background",
            }

        elif self.dataset_type == "target":
            return {
                0: "Background",
                1: "Tissue",
                2: "Target",
            }

        elif self.dataset_type == "interpolai":
            return {
                0: "Islet",
                1: "Epithelium",
                2: "Smooth muscle",
                3: "Fat",
                4: "Acinus",
                5: "ECM",
                6: "Black, white and noise",
                7: "PanIN",
            }

        else:
            raise ValueError("Selected dataset_type not yet implemented.")


class TCGADataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_df,
        val_df,
        task="segmentation",
        classes=7,
        dataset_type="artifact",
        batch_size=8,
        num_workers=4,
        prefetch_factor=2,
        get_names=False,
    ):
        super().__init__()
        self.train_df = train_df
        self.val_df = val_df
        self.task = task
        self.classes = classes
        self.dataset_type = dataset_type

        self.train_df = self.train_df.reset_index(drop=True)
        self.val_df = self.val_df.reset_index(drop=True)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor if self.num_workers > 0 else None
        # Workers start with "spawn" instead of "fork": forking the main process when it already
        # has threads running (wandb, CUDA, torch) randomly aborts the workers.
        # Scripts that use this DataModule need the `if __name__ == "__main__":` guard.
        self.mp_context = "spawn" if self.num_workers > 0 else None

        self.get_names = get_names

    def setup(self, stage=None):
        self.train_dataset = TCGA_Artifact_Detection(
            self.train_df,
            mode="training",
            task=self.task,
            classes=self.classes,
            dataset_type=self.dataset_type,
            get_names=self.get_names,
        )
        self.val_dataset = TCGA_Artifact_Detection(
            self.val_df,
            mode="validation",
            task=self.task,
            classes=self.classes,
            dataset_type=self.dataset_type,
            get_names=self.get_names,
        )
        self.test_dataset = self.val_dataset  # Change this after

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=True if self.num_workers > 0 else False,
            multiprocessing_context=self.mp_context,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False,
            multiprocessing_context=self.mp_context,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False,
            multiprocessing_context=self.mp_context,
            pin_memory=True,
        )


########################################################################################
# Training loop (same metrics and best-epoch selection as artifact_detection.py,
# plus the encoder learning rate, warmup + cosine schedule and wandb example tiles)
########################################################################################
class LitSegModel(pl.LightningModule):
    def __init__(
        self,
        model,
        num_classes=7,
        lr=1e-3,
        loss_fn="cross_entropy",
        weight_decay=1e-3,
        task="segmentation",
        wandb_active=False,
        dataset_type=None,
        hd95_in_validation=True,
        encoder_lr=1e-5,
        warmup_epochs=1,
    ):
        """
        model: ViT (UNI2-h / Virchow2) segmentation / classification network
        num_classes: number of model outputs (7 / 3 / 8 mask classes, 1 binary, 5 multilabel)
        lr: learning rate of the new head / decoder
        encoder_lr: learning rate of the unfrozen encoder blocks (ignored if frozen)
        dataset_type: "artifact", "target" or "interpolai" (inferred from num_classes if None)
        hd95_in_validation: HD95 runs on CPU and is slower; set False to only compute it in test
        """
        super().__init__()
        self.model = model
        self.hd95_in_validation = hd95_in_validation

        # Best epoch tracking (the saved model uses the weights of the best epoch)
        self.best_metric_name = {
            "segmentation": "val_dice",  # macro Dice without background
            "binary_classification": "val_auc",
            "multilabel_classification": "val_auc_macro",
        }.get(task)
        self.best_score = float("-inf")
        self.best_epoch = None
        self.best_state_dict = None
        self.lr = lr
        self.num_classes = num_classes
        self.task = task
        self.wandb_active = wandb_active
        self.loss_fn_name = loss_fn
        self.weight_decay = weight_decay
        self.encoder_lr = encoder_lr
        self.warmup_epochs = warmup_epochs

        # Validation images shown in wandb (binary classification only)
        self.n_val_examples = 8
        self.val_examples = []  # (image, label, prob): same slots every epoch
        self.val_errors = []  # (image, label, prob): misclassified in this epoch

        # Validation tiles shown in wandb (segmentation only)
        self.n_seg_examples = 6
        self.seg_examples = []  # first tiles that contain artifacts: same tiles every epoch
        self.seg_worst = []  # (pixel_error, item): the worst tiles of this epoch

        # Infer the dataset from the number of classes if not given
        if dataset_type is None and task == "segmentation":
            dataset_type = NUM_CLASSES_TO_DATASET.get(num_classes)
        self.dataset_type = dataset_type

        # Background class is excluded from the macro averages and from the per-class logs
        # (still trained on and still shown in the per-class printout)
        if task == "segmentation" and dataset_type in BACKGROUND_CLASS:
            self.metric_ignore_classes = [BACKGROUND_CLASS[dataset_type]]
        else:
            self.metric_ignore_classes = []
        self.metric_keep_classes = [
            i for i in range(num_classes) if i not in self.metric_ignore_classes
        ]

        # Class names for printing
        if num_classes == 3:
            self.class_names = ["Background", "Tissue", "Target"]
        elif num_classes == 7:
            self.class_names = [
                "Tissue",
                "Fold",
                "DarkSpot",
                "PenMarker",
                "Bubble",
                "OutOfFocus",
                "Background",
            ]
        elif num_classes == 8:
            self.class_names = [
                "Islet",
                "Epithelium",
                "SmoothMuscle",
                "Fat",
                "Acinus",
                "ECM",
                "Background",  # Black, white and noise
                "PanIN",
            ]
        else:
            self.class_names = [f"Class_{i}" for i in range(num_classes)]

        # Define loss function
        if task == "segmentation":
            # Choice of loss function for segmentation
            if loss_fn == "cross_entropy":
                self.loss_fn = nn.CrossEntropyLoss()

            elif loss_fn == "focal_loss":
                self.loss_fn = FocalLoss(
                    to_onehot_y=True,
                    gamma=2.0,
                )
            elif loss_fn == "dice_loss":
                self.loss_fn = DiceLoss(
                    to_onehot_y=True,  # converts (B,1,H,W) class indices → one-hot
                    softmax=True,  # applies softmax to logits
                )
            elif loss_fn == "dice_ce_loss":
                self.loss_fn = DiceCELoss(
                    to_onehot_y=True, softmax=True, lambda_dice=0.6, lambda_ce=0.4
                )
            else:
                raise ValueError(
                    "Invalid loss function name. Choose 'cross_entropy', 'focal_loss', 'dice_loss' or 'dice_ce_loss'."
                )

            # Per-class outputs (pixel level, accumulated over the whole set),
            # macro averaged over metric_keep_classes at epoch end.
            # Accuracy per class = TP / (TP + FN); Dice per class = pixel F1 = 2TP / (2TP + FP + FN)
            # Background pixels are kept, so predicting a class on background counts as FP.
            self.val_acc = MulticlassAccuracy(
                num_classes=self.num_classes, average=None
            )
            self.val_precision = MulticlassPrecision(
                num_classes=self.num_classes, average=None
            )
            self.val_dice = MulticlassF1Score(
                num_classes=self.num_classes, average=None
            )
            # HD95 per image, only for the classes that enter the statistics
            self.val_hd95 = HD95PerClass(
                num_classes=self.num_classes,
                classes_to_compute=self.metric_keep_classes,
            )

        # Task is binary classification
        elif task == "binary_classification":
            if loss_fn == "focal_loss":
                self.loss_fn = BinaryFocalLoss(gamma=2.0, alpha=0.65)
            elif loss_fn == "BCE_logits":
                self.loss_fn = nn.BCEWithLogitsLoss()
            else:
                raise ValueError(
                    "Invalid loss function name for classification. Choose 'BCE_logits' or 'focal_loss'."
                )

            self.val_acc = BinaryAccuracy()
            self.val_precision = BinaryPrecision()
            self.val_recall = BinaryRecall()
            self.val_auc = BinaryAUROC()
            self.val_f1 = BinaryF1Score()

        # Task is multilabel classification
        elif task == "multilabel_classification":
            if loss_fn == "BCE_logits":
                self.loss_fn = nn.BCEWithLogitsLoss()
            else:
                raise ValueError(
                    f"Other losses besides BCE_logits not implemented for task {task}."
                )

            # Define the multilabel classes
            if num_classes == 5:
                self.multilabel_class_names = [
                    "Fold",
                    "DarkSpot",
                    "PenMarker",
                    "Bubble",
                    "OutOfFocus",
                ]
            else:
                raise ValueError(
                    f"For {task} just the 5 classes version was implemented."
                )

            self.val_acc = MultilabelAccuracy(num_labels=5, threshold=0.5, average=None)
            self.val_precision = MultilabelPrecision(
                num_labels=5, threshold=0.5, average=None
            )
            self.val_recall = MultilabelRecall(
                num_labels=5, threshold=0.5, average=None
            )
            self.val_auc = MultilabelAUROC(num_labels=5, average=None)
            self.val_f1 = MultilabelF1Score(num_labels=5, threshold=0.5, average=None)

        else:
            raise ValueError(
                "Invalid task type. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'."
            )

    def forward(self, x):
        return self.model(x)

    ###########################################################################
    # Validation examples shown in wandb (binary classification)
    ###########################################################################
    def _collect_val_examples(self, batch_idx, img, targets, probs, preds):
        """
        Keeps a few validation tiles for wandb:
          - val_examples: the first tile of the first batches (the validation loader
            is not shuffled, so these are the same tiles every epoch)
          - val_errors: the first misclassified tiles of the epoch
        """
        if not self.wandb_active or self.trainer.sanity_checking:
            return

        n = self.n_val_examples
        if batch_idx < n and len(self.val_examples) < n:
            self.val_examples.append(
                (img[0].detach().cpu(), int(targets[0]), float(probs[0]))
            )

        for i in (preds != targets).nonzero(as_tuple=True)[0].tolist():
            if len(self.val_errors) >= n:
                break
            self.val_errors.append(
                (img[i].detach().cpu(), int(targets[i]), float(probs[i]))
            )

    @staticmethod
    def _to_wandb_image(item):
        img, label, prob = item
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        rgb = (img.float() * std + mean).clamp(0, 1)  # undo the ImageNet normalisation
        rgb = F.interpolate(
            rgb[None], size=(256, 256), mode="bilinear", align_corners=False
        )[0]
        arr = (rgb * 255).byte().permute(1, 2, 0).numpy()

        names = ("clean", "artifact")
        pred = int(prob > 0.5)
        caption = f"label={names[label]} | pred={names[pred]} | p(artifact)={prob:.2f}"
        return wandb.Image(arr, caption=caption)

    def _log_val_examples(self):
        if (
            self.wandb_active
            and self.logger is not None
            and self.trainer.is_global_zero
            and not self.trainer.sanity_checking
        ):
            payload = {}
            if self.val_examples:
                payload["val_examples"] = [
                    self._to_wandb_image(x) for x in self.val_examples
                ]
            if self.val_errors:
                payload["val_errors"] = [
                    self._to_wandb_image(x) for x in self.val_errors
                ]
            if payload:
                payload["trainer/global_step"] = self.global_step
                self.logger.experiment.log(payload)

        # Always reset, so the buffers never carry over to the next epoch
        self.val_examples, self.val_errors = [], []

    ###########################################################################
    # Validation examples shown in wandb (segmentation)
    ###########################################################################
    def _seg_item(self, img, mask, pred):
        """Un-normalised RGB tile + ground-truth and predicted masks, at 256x256."""
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        rgb = (img.detach().cpu().float() * std + mean).clamp(0, 1)
        rgb = F.interpolate(
            rgb[None], size=(256, 256), mode="bilinear", align_corners=False
        )[0]
        rgb = (rgb * 255).byte().permute(1, 2, 0).numpy()

        def small(m):  # nearest-neighbour keeps the class indices intact
            m = m.detach().cpu()[None, None].float()
            return F.interpolate(m, size=(256, 256), mode="nearest")[0, 0].byte().numpy()

        return rgb, small(mask), small(pred)

    def _collect_seg_examples(self, img, mask, preds):
        """
        Keeps a few validation tiles for wandb:
          - seg_examples: the first tiles that contain artifact pixels (the validation
            loader is not shuffled, so these are the same tiles every epoch)
          - seg_worst: the tiles with the largest fraction of wrongly labelled pixels
        """
        if not self.wandb_active or self.trainer.sanity_checking:
            return

        n = self.n_seg_examples
        err = (preds != mask).flatten(1).float().mean(1)  # (B,)

        if self.num_classes == 7:
            # artifact classes are 1..5 (Fold, DarkSpot, PenMarker, Bubble, OutOfFocus)
            art = ((mask >= 1) & (mask <= 5)).flatten(1).float().mean(1)
            has_artifact = art >= 0.005
        else:
            has_artifact = torch.ones_like(err, dtype=torch.bool)

        for i in range(img.shape[0]):
            if len(self.seg_examples) < n and bool(has_artifact[i]):
                self.seg_examples.append(self._seg_item(img[i], mask[i], preds[i]))

            e = float(err[i])
            if len(self.seg_worst) < n or e > self.seg_worst[-1][0]:
                self.seg_worst.append((e, self._seg_item(img[i], mask[i], preds[i])))
                self.seg_worst.sort(key=lambda t: t[0], reverse=True)
                self.seg_worst = self.seg_worst[:n]

    def _seg_to_wandb_image(self, item, pixel_error=None):
        rgb, gt, pred = item
        labels = {i: self.class_names[i] for i in range(self.num_classes)}

        def summary(m):
            parts = []
            for c in range(self.num_classes):
                frac = float((m == c).mean())
                # skip the two big classes (Tissue = 0 and Background = last) to keep it short
                if self.num_classes == 7 and c in (0, 6):
                    continue
                if frac >= 0.001:
                    parts.append(f"{labels[c]} {100 * frac:.1f}%")
            return ", ".join(parts) if parts else "no artifact"

        caption = f"GT: {summary(gt)} | Pred: {summary(pred)}"
        if pixel_error is not None:
            caption += f" | pixel error {100 * pixel_error:.1f}%"

        return wandb.Image(
            rgb,
            caption=caption,
            masks={
                "ground_truth": {"mask_data": gt, "class_labels": labels},
                "prediction": {"mask_data": pred, "class_labels": labels},
            },
        )

    def _log_seg_examples(self):
        if (
            self.wandb_active
            and self.logger is not None
            and self.trainer.is_global_zero
            and not self.trainer.sanity_checking
        ):
            payload = {}
            if self.seg_examples:
                payload["val_seg_examples"] = [
                    self._seg_to_wandb_image(x) for x in self.seg_examples
                ]
            if self.seg_worst:
                payload["val_seg_worst"] = [
                    self._seg_to_wandb_image(item, pixel_error=e)
                    for e, item in self.seg_worst
                ]
            if payload:
                payload["trainer/global_step"] = self.global_step
                self.logger.experiment.log(payload)

        # Always reset, so the buffers never carry over to the next epoch
        self.seg_examples, self.seg_worst = [], []

    ###########################################################################
    # Training / validation / test steps
    ###########################################################################
    def training_step(self, batch, batch_idx):

        if (
            self.task == "binary_classification"
            or self.task == "multilabel_classification"
        ):
            img, label = batch  # label shape (B,)
            logits = self.forward(img)  # shape (B, num_classes)

            if self.task == "binary_classification":
                label = label.float()
                logits = logits.squeeze(1)  # shape (B) - the network outputs (B,1)

            elif self.task == "multilabel_classification":
                label = label.float()
            else:
                raise Exception(
                    "Other types of classification besides binary and multilabel were not yet implemented."
                )

            loss = self.loss_fn(logits, label)

        # Task is segmentation
        elif self.task == "segmentation":
            img, mask = batch  # mask shape (B, H, W)
            logits = self.forward(img)  # shape (B, num_classes, H, W)

            if self.loss_fn_name == "cross_entropy":
                loss = self.loss_fn(logits, mask.long())
            else:
                loss = self.loss_fn(
                    logits, mask.unsqueeze(1).long()
                )  # Monai requires (B,1,H,W)

        else:
            raise Exception(
                "Selected task not yet implemented. Choose 'segmentation', 'binary_classification' or 'multilabel_classification'."
            )

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):

        if (
            self.task == "binary_classification"
            or self.task == "multilabel_classification"
        ):
            img, label = batch  # label shape (B,)
            logits = self.forward(img)  # shape (B, num_classes)

            if self.task == "binary_classification":
                label = label.float()
                logits = logits.squeeze(1)  # shape (B,)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()

            # multilabel classification
            elif self.task == "multilabel_classification":
                label = label.float()
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()

            else:
                raise Exception("The chosen task type was not implemented.")

            # Convert targets to int
            targets = label.int()

            # Update calculation for the metrics
            self._update_classification_metrics(preds, probs, targets)

            # Keep a few tiles to show in wandb
            if self.task == "binary_classification":
                self._collect_val_examples(batch_idx, img, targets, probs, preds)

            # Classification loss
            loss = self.loss_fn(logits, label)

        # Task is segmentation
        elif self.task == "segmentation":
            img, mask = batch  # mask shape (B, H, W)
            logits = self.forward(img)  # shape (B, num_classes, H, W)

            if self.loss_fn_name == "cross_entropy":
                loss = self.loss_fn(logits, mask.long())
            else:
                loss = self.loss_fn(
                    logits, mask.unsqueeze(1).long()
                )  # Monai requires (B,1,H,W)

            preds = logits.argmax(dim=1)
            self._update_segmentation_metrics(
                preds, mask, compute_hd95=self.hd95_in_validation
            )

            # Keep a few tiles to show in wandb
            self._collect_seg_examples(img, mask, preds)

        else:
            raise ValueError(
                "Invalid task type. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'."
            )

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    # Test loop, to use as Trainer.test(model, datamodule)
    def test_step(self, batch, batch_idx):

        if (
            self.task == "binary_classification"
            or self.task == "multilabel_classification"
        ):
            img, label = batch  # label shape (B,)
            logits = self.forward(img)  # shape (B, num_classes)

            if self.task == "binary_classification":
                label = label.float()
                logits = logits.squeeze(1)  # shape (B,)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()

            # multilabel classification
            elif self.task == "multilabel_classification":
                label = label.float()
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()

            else:
                raise Exception("The chosen task type was not implemented.")

            # transform targets
            targets = label.int()

            # Update calculation for the metrics
            self._update_classification_metrics(preds, probs, targets)

        # Task is segmentation
        elif self.task == "segmentation":
            img, mask = batch[0], batch[1]  # mask shape (B, H, W)
            logits = self.forward(img)  # shape (B, num_classes, H, W)

            preds = logits.argmax(dim=1)
            self._update_segmentation_metrics(preds, mask, compute_hd95=True)

        else:
            raise ValueError(
                "Invalid task type. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'."
            )

    def _update_classification_metrics(self, preds, probs, targets):
        self.val_acc.update(preds, targets)
        self.val_precision.update(preds, targets)
        self.val_recall.update(preds, targets)
        self.val_auc.update(probs, targets)
        self.val_f1.update(preds, targets)

    def _update_segmentation_metrics(self, preds, mask, compute_hd95=True):
        self.val_acc.update(preds, mask)
        self.val_precision.update(preds, mask)
        self.val_dice.update(preds, mask)
        if compute_hd95:
            self.val_hd95.update(preds, mask)

    # Compute, log and print the metrics at the end of each epoch (stage = "val" or "test")
    def _log_epoch_metrics(self, stage):

        print(f"\n--- [{stage}] Epoch {self.current_epoch} Per-Class Metrics ---")

        if self.task == "segmentation":
            keep = self.metric_keep_classes  # background excluded

            per_class = {
                "acc": self.val_acc.compute(),
                "precision": self.val_precision.compute(),
                "dice": self.val_dice.compute(),
            }
            if self.val_hd95.hd_count.sum() > 0:
                per_class["hd95"] = self.val_hd95.compute()

            self.val_acc.reset()
            self.val_precision.reset()
            self.val_dice.reset()
            self.val_hd95.reset()

            # Macro average over the non-background classes
            for name, values in per_class.items():
                self.log(
                    f"{stage}_{name}_epoch",
                    values[keep].nanmean(),
                    prog_bar=name in ("acc", "dice"),
                )

            # Per class (non-background only)
            for i in keep:
                for name, values in per_class.items():
                    self.log(f"{stage}_{name}_{self.class_names[i]}", values[i])

            # Printout
            print(f"  {'Class':<16}" + "".join(f"{n:>11}" for n in per_class))
            for i, class_name in enumerate(self.class_names):
                line = "".join(f"{v[i].item():>11.4f}" for v in per_class.values())
                excluded = "  (excluded)" if i not in keep else ""
                print(f"  {class_name:<16}{line}{excluded}")
            line = "".join(
                f"{v[keep].nanmean().item():>11.4f}" for v in per_class.values()
            )
            print(f"  {'Macro (no bg)':<16}{line}")

            # Score used to choose the best epoch: macro Dice without background
            return per_class["dice"][keep].nanmean()

        elif self.task == "binary_classification":
            metrics = {
                "acc": self.val_acc.compute(),
                "precision": self.val_precision.compute(),
                "recall": self.val_recall.compute(),
                "auc": self.val_auc.compute(),
                "f1": self.val_f1.compute(),
            }
            for name, value in metrics.items():
                self.log(f"{stage}_{name}_epoch", value, prog_bar=True)

            self.val_acc.reset()
            self.val_precision.reset()
            self.val_recall.reset()
            self.val_auc.reset()
            self.val_f1.reset()

            print("  " + ", ".join(f"{n}: {v.item():.4f}" for n, v in metrics.items()))

            # Score used to choose the best epoch: AUC
            return metrics["auc"]

        elif self.task == "multilabel_classification":
            metrics = {
                "acc": self.val_acc.compute(),
                "precision": self.val_precision.compute(),
                "recall": self.val_recall.compute(),
                "auc": self.val_auc.compute(),
                "f1": self.val_f1.compute(),
            }

            for i, class_name in enumerate(self.multilabel_class_names):
                for name, values in metrics.items():
                    self.log(f"{stage}_{name}_{class_name}", values[i], prog_bar=False)
                print(
                    f"  {class_name}: "
                    + ", ".join(f"{n}={v[i].item():.4f}" for n, v in metrics.items())
                )

            for name, values in metrics.items():
                self.log(f"{stage}_{name}_macro", torch.nanmean(values), prog_bar=True)

            self.val_acc.reset()
            self.val_precision.reset()
            self.val_recall.reset()
            self.val_auc.reset()
            self.val_f1.reset()

            # Score used to choose the best epoch: macro AUC
            return torch.nanmean(metrics["auc"])

        else:
            raise Exception("Chosen task was not implemented.")

    def on_validation_epoch_end(self):
        # Example tiles for wandb (no-op when wandb is off)
        self._log_val_examples()
        self._log_seg_examples()

        score = self._log_epoch_metrics("val")

        # Keep a CPU copy of the weights of the best epoch (sanity check does not count)
        if self.trainer.sanity_checking or score is None or torch.isnan(score):
            return
        score = score.item()
        if score > self.best_score:
            self.best_score = score
            self.best_epoch = self.current_epoch
            self.best_state_dict = {
                k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
            }
        print(
            f"  Best {self.best_metric_name}: {self.best_score:.4f} (epoch {self.best_epoch})"
        )
        self.log(f"best_{self.best_metric_name}", self.best_score)

    def on_test_epoch_end(self):
        self._log_epoch_metrics("test")

    # Predict the mask for every sample in the batch
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        img, mask = batch

        logits = self.forward(img)
        preds = logits.argmax(dim=1)

        return {
            "image": img.detach().cpu(),
            "mask": mask.detach().cpu(),
            "preds": preds.detach().cpu(),
        }

    def configure_optimizers(self):
        # Two parameter groups: pretrained encoder blocks (low lr) and new head (higher lr)
        encoder_params = [
            p for p in self.model.encoder.parameters() if p.requires_grad
        ]
        encoder_ids = {id(p) for p in self.model.encoder.parameters()}
        head_params = [
            p
            for p in self.model.parameters()
            if p.requires_grad and id(p) not in encoder_ids
        ]

        param_groups = [{"params": head_params, "lr": self.lr}]
        if len(encoder_params) > 0:
            param_groups.append({"params": encoder_params, "lr": self.encoder_lr})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        # Linear warmup + cosine decay, updated every step
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        steps_per_epoch = max(1, total_steps // max(1, self.trainer.max_epochs))
        warmup_steps = min(self.warmup_epochs * steps_per_epoch, total_steps // 2)

        def lr_lambda(step):
            if step < warmup_steps:
                return (step + 1) / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


########################################################################################
# MAIN CODE
# Can be imported and called from a launcher script (e.g. many_launch.py):
#   from model_training_scripts.uni2_upernet import run_training
#   results = run_training(dataset_type="artifact", backbone="uni2h", freeze_mode="frozen")
########################################################################################
DATASET_CSV = {
    "artifact": "/media/general_storage6/jsmstorage/artifact_detection/datasets/tcga_artifact_dataset/mixed_quality_dataset/tcga_artifact_mixed_quality_pairs.csv",
    "target": "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/clean_with_target/tcga_clean_with_target.csv",
    "interpolai": "/media/general_storage6/jsmstorage/artifact_detection/datasets/JH_interpolAI/training_data/interpolai_training_1000x1000.csv",
}
DATASET_NUM_CLASSES = {"artifact": 7, "target": 3, "interpolai": 8}


def run_training(
    task="segmentation",  # "segmentation", "binary_classification" or "multilabel_classification"
    dataset_type="artifact",  # "artifact" (7 classes), "target" (3) or "interpolai" (8)
    backbone="virchow2",  # "uni2h" or "virchow2"
    decoder="upernet",  # segmentation only: "upernet" or "light"
    freeze_mode="partial",  # "frozen" (linear probe / frozen encoder), "partial" or "full"
    n_unfrozen_blocks=8,  # "partial" only; default: 1/3 of the blocks (8 UNI2-h, 11 Virchow2)
    rgb_skip=False,  # segmentation only: full-resolution pixel stem joined before the classifier
    norm_all_levels=True,  # LayerNorm on all 4 encoder levels
    grad_checkpointing=False,  # saves memory when fine-tuning the encoder
    backbone_checkpoint=None,  # None = download from Hugging Face; or a local pytorch_model.bin
    hf_token=None,  # default: HF_TOKEN environment variable
    loss_func=None,  # default: "dice_ce_loss" (segmentation) / "BCE_logits" (classification)
    batch_size=8,
    max_epochs=20,
    learning_rate=1e-3,  # head / decoder learning rate
    encoder_lr=1e-5,  # encoder learning rate (only used if not frozen)
    weight_decay=1e-4,  # AdamW weight decay
    warmup_epochs=1,
    precision="bf16-mixed",  # "16-mixed" on GPUs without bf16 support, "32" to disable
    seed=42,
    wandb_active=True,
    devices=(0,),  # GPU indices (ignored on CPU)
    accelerator="gpu",  # "gpu" or "cpu"
    limit_train_batches=1.0,  # < 1.0 (fraction) or int (number of batches) for quick tests
    limit_val_batches=1.0,
    num_workers=8,
    prefetch_factor=2,  # Number of batches to prefetch for DataLoader
    save_model=True,
    run_name=None,  # default: built from the settings (see below)
    hd95_in_validation=True,  # HD95 every validation epoch (slower). Always computed in test.
):
    ########################################
    # Setting the variables
    ########################################
    if dataset_type not in DATASET_CSV:
        raise ValueError(
            "Invalid dataset type. Choose 'artifact', 'target', or 'interpolai'."
        )
    if task != "segmentation" and dataset_type != "artifact":
        raise ValueError(f"Task '{task}' is only implemented for dataset_type='artifact'.")
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}.")

    NUM_CLASSES = DATASET_NUM_CLASSES[dataset_type]
    PATH_TO_DATASET_CSV = DATASET_CSV[dataset_type]

    BACKBONE_CFG = BACKBONES[backbone]
    ENCODER_NAME = BACKBONE_CFG["encoder_name"]
    INPUT_SIZE = BACKBONE_CFG["input_size"]
    # The dataset / wandb visualisations normalise with IMAGENET_MEAN / IMAGENET_STD
    assert (
        BACKBONE_CFG["mean"] == IMAGENET_MEAN and BACKBONE_CFG["std"] == IMAGENET_STD
    ), "backbone normalisation differs from the ImageNet values used by the dataset"
    if n_unfrozen_blocks is None:
        n_unfrozen_blocks = BACKBONE_CFG["n_unfrozen_blocks"]
    if hf_token is None:
        hf_token = os.environ.get("HF_TOKEN")
    if loss_func is None:
        loss_func = "dice_ce_loss" if task == "segmentation" else "BCE_logits"

    # Run name: "partial" also records how many blocks are unfrozen (e.g. partial11)
    freeze_tag = (
        f"{freeze_mode}{n_unfrozen_blocks}" if freeze_mode == "partial" else freeze_mode
    )
    if run_name is None:
        run_name = f"{task}_{dataset_type}_{backbone}_{INPUT_SIZE}_{freeze_tag}_{loss_func}"
        if task == "segmentation" and decoder != "light":
            run_name += f"_{decoder}"  # "light" keeps the earlier run names
        if task == "segmentation" and rgb_skip:
            run_name += "_rgbskip"

    # Artifact and InterpolAI tiles are 1000x1000 -> validation split into 4 crops of 512x512.
    # Target tiles are already 512x512 (4 crops would just repeat each image 4 times).
    VAL_CROPS = dataset_type != "target"

    # Setting the seed
    set_seed(seed)
    pl.seed_everything(seed)

    # Read the csv containing the image and mask paths for each example
    full_database = pd.read_csv(PATH_TO_DATASET_CSV, delimiter=",")

    # Split the dataset into training and validation sets (80% training, 20% validation)
    if dataset_type == "target":
        # tl-/tr-/bl-/br- files are crops of the same original tile -> keep them in the same split
        groups = full_database[full_database.columns[1]].map(
            lambda p: re.sub(r"^(tl|tr|bl|br)-", "", os.path.basename(p))
        )
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_idx, val_idx = next(splitter.split(full_database, groups=groups))
        training_df = full_database.iloc[train_idx]
        validation_df = full_database.iloc[val_idx]
    else:
        training_df, validation_df = train_test_split(
            full_database,
            test_size=0.2,  # 20% validation
            random_state=seed,  # ensures reproducibility
            shuffle=True,
        )

    # 1000 x 1000 validation tiles -> four 512x512 corner crops (tl, tr, bl, br)
    if VAL_CROPS:
        val_rows = []
        for _, row in validation_df.iterrows():
            for crop in ["tl", "tr", "bl", "br"]:
                new_row = row.copy()
                new_row["crop"] = crop
                val_rows.append(new_row)

        validation_df = pd.DataFrame(val_rows).reset_index(drop=True)

    print(
        f"Training samples: {len(training_df)}, Validation samples: {len(validation_df)}"
    )

    # Wandb INITIALIZATION
    # Never hardcode the key: run `wandb login` once, or export WANDB_API_KEY=...
    if wandb_active:
        print("Activating wandb")
        wandb_key = os.environ.get("WANDB_API_KEY")
        if wandb_key:
            wandb.login(key=wandb_key)
        else:
            wandb.login()  # uses the key stored by `wandb login`

    # Define wandb project name
    PROJECT_NAME = (
        "Hopkins segmentation" if task == "segmentation" else "Hopkins classification"
    )
    PROJECT_NAME = PROJECT_NAME + " " + dataset_type

    # Let Lightning handle the initialization
    wandb_logger = WandbLogger(
        project=PROJECT_NAME,
        name=run_name,
        tags=[backbone, freeze_mode],
        offline=not wandb_active,  # If wandb_active is True, sends it all to wandb online
        config={
            "model": backbone,
            "task": task,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "max_epochs": max_epochs,
            "lr": learning_rate,
            "encoder_lr": encoder_lr,
            "weight_decay": weight_decay,
            "warmup_epochs": warmup_epochs,
            "precision": precision,
            "loss_function": loss_func,
            "encoder": ENCODER_NAME,
            "input_size": INPUT_SIZE,
            "freeze_mode": freeze_mode,
            "n_unfrozen_blocks": n_unfrozen_blocks,
            "rgb_skip": rgb_skip,
            "decoder": decoder,
            "norm_all_levels": norm_all_levels,
        },
    )

    # Number of model outputs
    if task == "segmentation":
        num_classes = NUM_CLASSES
    elif task == "binary_classification":
        num_classes = 1  # Binary classification (artifact present or not)
    elif task == "multilabel_classification":
        num_classes = 5  # 5 artifact classes, besides background and tissue
    else:
        raise ValueError(
            "Invalid task. Choose 'segmentation', 'binary_classification' or 'multilabel_classification'."
        )

    # Build the model
    model = vit_model_selector(
        task,
        num_classes,
        backbone=backbone,
        checkpoint_path=backbone_checkpoint,
        hf_token=hf_token,
        freeze_mode=freeze_mode,
        n_unfrozen_blocks=n_unfrozen_blocks,
        grad_checkpointing=grad_checkpointing,
        rgb_skip=rgb_skip,
        decoder=decoder,
        norm_all_levels=norm_all_levels,
    )

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_trainable:,} / {n_total:,}")

    # Build the data module
    data_module = TCGADataModule(
        train_df=training_df,
        val_df=validation_df,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        task=task,
        classes=num_classes,
        dataset_type=dataset_type,
    )

    # Build the training loop
    lit_model = LitSegModel(
        model=model,
        num_classes=num_classes,
        lr=learning_rate,
        loss_fn=loss_func,
        weight_decay=weight_decay,
        task=task,
        wandb_active=wandb_active,
        dataset_type=dataset_type,
        hd95_in_validation=hd95_in_validation,
        encoder_lr=encoder_lr,
        warmup_epochs=warmup_epochs,
    )

    # No wandb_logger.watch(): logging histograms of the weights / gradients makes
    # training much slower (same choice as artifact_detection.py).

    # Fit the model to the data
    trainer = pl.Trainer(
        accelerator=accelerator,
        # CPU takes a number of processes, not GPU indices
        devices=1 if accelerator == "cpu" else list(devices),
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        max_epochs=max_epochs,
        precision=precision,
        log_every_n_steps=25,
        logger=wandb_logger,
        callbacks=[LearningRateMonitor(logging_interval="step")],
    )

    trainer.fit(lit_model, datamodule=data_module)

    # Metrics of the last validation epoch (returned to the launcher)
    results = {
        k: v.item() if torch.is_tensor(v) else v
        for k, v in trainer.callback_metrics.items()
    }
    results["run_name"] = run_name
    results["best_epoch"] = lit_model.best_epoch
    results[f"best_{lit_model.best_metric_name}"] = lit_model.best_score
    save_path = None

    # Weights of the best validation epoch (Dice for segmentation, AUC for classification).
    # Falls back to the last epoch if no valid score was ever computed.
    if lit_model.best_state_dict is not None:
        best_state_dict = lit_model.best_state_dict
        print(
            f"\nBest epoch: {lit_model.best_epoch} "
            f"({lit_model.best_metric_name} = {lit_model.best_score:.4f})"
        )
    else:
        best_state_dict = model.state_dict()
        print("\nNo valid validation score, saving the last epoch.")

    # Save after training
    if save_model:
        base_path = (
            f"/media/general_storage6/bgvstorage/JohnsHopkins/JH_checkpoints/FM/{backbone}"
        )

        # Define the path to save the models
        if task == "segmentation":
            if dataset_type == "artifact":
                save_path = base_path + f"/artifact_segmentation_models/{run_name}.pth"
            elif dataset_type == "target":
                save_path = base_path + f"/baseline_target_models/{run_name}.pth"
            elif dataset_type == "interpolai":
                save_path = base_path + f"/baseline_interpolai_models/{run_name}.pth"
        elif task == "binary_classification":
            save_path = base_path + f"/detection_models/{run_name}_binary.pth"
        elif task == "multilabel_classification":
            save_path = base_path + f"/detection_models/{run_name}_multilabel.pth"

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state_dict,
                "model_type": backbone,
                "num_classes": num_classes,
                "encoder_name": ENCODER_NAME,
                "best_epoch": lit_model.best_epoch,
                "best_metric": lit_model.best_metric_name,
                "best_score": lit_model.best_score,
                # needed to rebuild the ViT model before loading the weights
                "task": task,
                "freeze_mode": freeze_mode,
                "n_unfrozen_blocks": n_unfrozen_blocks,
                "rgb_skip": rgb_skip,
                "decoder": decoder,
                "norm_all_levels": norm_all_levels,
                "normalization": {"mean": BACKBONE_CFG["mean"], "std": BACKBONE_CFG["std"]},
                "input_size": INPUT_SIZE,
            },
            save_path,
        )
        print(f"Model (best epoch) saved to {save_path}")

    results["save_path"] = save_path

    # Always close the run (the offline logger also opens one). Otherwise, when run_training
    # is called several times in the same process, the next WandbLogger reuses this run.
    wandb.finish()

    # Free GPU memory before the next configuration
    del trainer, lit_model, model, data_module
    torch.cuda.empty_cache()

    return results


if __name__ == "__main__":
    # Command line arguments. Without arguments, the defaults are used.
    parser = argparse.ArgumentParser(
        description="Train UNI2-h / Virchow2 artifact detection / segmentation models"
    )
    parser.add_argument(
        "--task",
        default="segmentation",
        choices=["segmentation", "binary_classification", "multilabel_classification"],
    )
    parser.add_argument(
        "--dataset_type",
        default="artifact",
        choices=["artifact", "target", "interpolai"],
    )
    parser.add_argument("--backbone", default="virchow2", choices=list(BACKBONES))
    parser.add_argument("--decoder", default="upernet", choices=["upernet", "light"])
    parser.add_argument(
        "--freeze_mode", default="full", choices=["frozen", "partial", "full"]
    )
    parser.add_argument(
        "--n_unfrozen_blocks",
        type=int,
        default=None,
        help="partial only (default: 8 for uni2h, 11 for virchow2)",
    )
    parser.add_argument("--rgb_skip", action="store_true")
    parser.add_argument(
        "--no_norm_all_levels",
        action="store_true",
        help="LayerNorm only on the last encoder level",
    )
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument(
        "--backbone_checkpoint",
        default=None,
        help="local pytorch_model.bin (default: download from Hugging Face)",
    )
    parser.add_argument("--loss_func", default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--precision", default="bf16-mixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument(
        "--limit_train_batches",
        type=float,
        default=1.0,
        help="fraction (<= 1.0) or number (> 1) of training batches per epoch, for quick tests",
    )
    parser.add_argument("--limit_val_batches", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--wandb", action="store_true", help="log online to wandb")
    parser.add_argument(
        "--no_save", action="store_true", help="do not save the final model"
    )
    parser.add_argument(
        "--no_hd95_val", action="store_true", help="HD95 only in test, not every epoch"
    )
    args = parser.parse_args()

    run_training(
        task=args.task,
        dataset_type=args.dataset_type,
        backbone=args.backbone,
        decoder=args.decoder,
        freeze_mode=args.freeze_mode,
        n_unfrozen_blocks=args.n_unfrozen_blocks,
        rgb_skip=args.rgb_skip,
        norm_all_levels=not args.no_norm_all_levels,
        grad_checkpointing=args.grad_checkpointing,
        backbone_checkpoint=args.backbone_checkpoint,
        loss_func=args.loss_func,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.lr,
        encoder_lr=args.encoder_lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        precision=args.precision,
        seed=args.seed,
        wandb_active=args.wandb,
        devices=[args.device],
        accelerator=args.accelerator,
        # Lightning reads a float as a fraction and an int as a number of batches
        limit_train_batches=(
            int(args.limit_train_batches)
            if args.limit_train_batches > 1
            else args.limit_train_batches
        ),
        limit_val_batches=(
            int(args.limit_val_batches)
            if args.limit_val_batches > 1
            else args.limit_val_batches
        ),
        num_workers=args.num_workers,
        save_model=not args.no_save,
        run_name=args.run_name,
        hd95_in_validation=not args.no_hd95_val,
    )