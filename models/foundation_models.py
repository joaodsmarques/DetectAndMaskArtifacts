"""
Pathology foundation models (UNI2-h / Virchow2) for artifact classification and segmentation.
Taken from codigo_beatriz/artifact_detection_fm.py (model part only).

  - "uni2h":    UNI2-h (MahmoodLab/UNI2-h): ViT-H/14, 8 register tokens, 24 blocks, 1536-dim.
  - "virchow2": Virchow2 (paige-ai/Virchow2): ViT-H/14, 4 register tokens, 32 blocks, 1280-dim.

Both are gated Hugging Face repos: the first run needs HF_TOKEN (or `huggingface-cli login`)
with access granted, or a local pytorch_model.bin passed as checkpoint_path.
Weights are cached in $HF_HOME / $HF_HUB_CACHE.

Entry point: vit_model_selector(task, num_classes, backbone=..., freeze_mode=..., ...)
  - segmentation -> ViTUperNet (default) or ViTSegmentation ("light" decoder)
  - classification -> ViTClassifier (linear head on CLS + mean patch token)
"""

import os

import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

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

