"""
This code supports segmentation of the 7 class artifact dataset, binary detection and multilabel detection.
It also supports the special case of training a baseline model for artificial target detection.

Models: the CNNs of models/models.py (unet, deeplab, efficientnet, resnet, ...) and the pathology
foundation models UNI2-h ("uni2h") and Virchow2 ("virchow2") from models/foundation_models.py.
For the foundation models (same setup as codigo_beatriz/artifact_detection_fm.py):
  - --freeze_mode frozen / partial (last 1/3 of the blocks) / full, --decoder upernet / light
  - AdamW, encoder lr (--encoder_lr) lower than the head lr, warmup + cosine schedule, bf16
  - the weights come from Hugging Face (gated: needs HF_TOKEN) or --backbone_checkpoint
Example:
  python artifact_detection.py --task segmentation --dataset_type artifact --arg_model virchow2 --freeze_mode partial --wandb
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
import warnings

import albumentations as A
import cv2
import lightning as pl
import numpy as np
import pandas as pd
import torch
import wandb
from albumentations.pytorch import ToTensorV2
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from monai.losses import DiceCELoss, DiceLoss, FocalLoss
from monai.metrics import compute_hausdorff_distance
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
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
from models import (
    FOUNDATION_MODELS,
    classification_model_selector,
    segmentation_model_selector,
)


# Set the same seed for all the generators
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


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

# Used when LitSegModel is built without dataset_type (e.g. pipeline_scripts/test_pipeline.py)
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


# Dataset class for TCGA artifact detection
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

        # Define transforms variable for background class
        if self.dataset_type == "artifact" or self.dataset_type == "interpolai":
            fill_value = 7
        else:
            fill_value = 0

        # Normalize images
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
                # 3. Color & Stain Variability
                A.RandomBrightnessContrast(-0.1, 0.1, p=0.3),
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
                # Albumentations normalization following imagenet values
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]
        )

        # Normalize validation images
        self.val_transform = A.Compose(
            [
                # A.PadIfNeeded(min_height=512, min_width=512,
                #            border_mode=0, mask_value=7),
                # A.CenterCrop(height=512, width=512, p=1.0),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]
        )
        # This code requires the following organization for the image, pairs
        # Column 0 = mask paths
        # Column 1 = tile paths
        self.mask_path = df_dataset[df_dataset.columns[0]]
        self.tile_path = df_dataset[df_dataset.columns[1]]

        # Number of classes in total on masks
        self.classes = classes

        # Task can be segmentation or classification
        self.task = task

    def transform(self, image, mask):

        # Convert PIL to numpy
        image = np.array(image)
        mask = np.array(mask)

        # ------------------------------
        # Apply augmentations
        # ------------------------------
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
            # Tissue becomes class 0, backgroun becomes class 6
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

    # Get a random sample of the dataset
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

        # Visualize the images and masks
        # visualize_tile_mask(image, mask, alpha=0.45)

        # Applies transformations and checks inside if everything is ok
        image, mask = self.transform(image, mask)

        if self.task == "segmentation":
            # visualize_tensor_tile_and_mask(image, mask, alpha=0.45)
            # input("Press Enter to continue...")  # Pause after visualization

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
            ).long()  # It is considered an image with artifacts if at least 0.5% of the image is covered by artifacts (this threshold can be tuned)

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

            # For each pixel checks if it is above a certain ratio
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

    # Get the target names of the dataset
    # Classes keep relative position, but from 0 to 6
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


# Training loop class using PyTorch Lightning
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
        encoder_lr=None,
        warmup_epochs=1,
    ):
        """
        model: your segmentation network
        num_classes: number of mask classes (0–6)
        dataset_type: "artifact", "target" or "interpolai" (inferred from num_classes if None)
        hd95_in_validation: HD95 runs on CPU and is slower; set False to only compute it in test
        encoder_lr: foundation models only (model.encoder). If set: AdamW with this lr for the
                    encoder and lr for the head/decoder, linear warmup + cosine decay.
                    None (CNNs): Adam with lr for everything, as before.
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

        # Infer the dataset from the number of classes if not given (keeps old scripts working)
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
                    # weight=torch.tensor([0.1, 0.6, 0.6, 0.6, 0.6, 0.6, 0.2])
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
                    "Invalid loss function name. Choose 'cross_entropy' or 'focal_loss'."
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

            # Metrics for multilabel accuracy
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
                "Selected task not yet implemented. Choose 'segmentation' or 'binary_segmentation'"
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

    # Just for wandb to get the metrics at the end of each epoch
    def on_validation_epoch_end(self):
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

    # PRedict the mask for every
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
        # CNNs: same optimizer as always
        if self.encoder_lr is None:
            optimizer = torch.optim.Adam(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            return optimizer

        # Foundation models: pretrained encoder (low lr) and new head / decoder (higher lr)
        encoder_ids = {id(p) for p in self.model.encoder.parameters()}
        encoder_params = [p for p in self.model.encoder.parameters() if p.requires_grad]
        head_params = [
            p
            for p in self.model.parameters()
            if p.requires_grad and id(p) not in encoder_ids
        ]
        param_groups = [{"params": head_params, "lr": self.lr}]
        if len(encoder_params) > 0:  # empty when freeze_mode="frozen"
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


# MAIN CODE
# Can be imported and called from a launcher script (e.g. many_launch.py):
#   from model_training_scripts.artifact_detection import run_training
#   results = run_training(dataset_type="artifact", model_name="unet", loss_func="dice_ce_loss")
def run_training(
    task="segmentation",  # "segmentation", "binary_classification" or "multilabel_classification"
    dataset_type="artifact",  # "artifact" (7 classes), "target" (3) or "interpolai" (8)
    model_name="deeplab",  # seg: "unet", "unetpp", "deeplab", "efficientunetpp", "segformer" | cls: "efficientnet", "resnet" | both: "uni2h", "virchow2"
    encoder_name="resnet50",  # e.g. "resnet34", "timm-efficientnet-b6", ...
    loss_func="dice_ce_loss",  # seg: "cross_entropy", "focal_loss", "dice_loss", "dice_ce_loss" | cls: "BCE_logits", "focal_loss"
    batch_size=8,
    max_epochs=20,
    learning_rate=None,  # head lr. Default: 5e-4 (CNNs), 1e-3 (foundation models)
    weight_decay=1e-4,  # L2 regularization strength
    seed=42,
    wandb_active=True,
    wandb_key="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",
    devices=(0,),
    num_workers=8,
    prefetch_factor=2,  # Number of batches to prefetch for DataLoader
    save_model=True,
    run_name=None,  # default: f"{task}_{dataset_type}_{model_name}_{encoder_name}_{loss_func}"
    hd95_in_validation=True,  # HD95 every validation epoch (slower). Always computed in test.
    # ---- Foundation models only (model_name "uni2h" / "virchow2"), ignored for the CNNs ----
    freeze_mode="partial",  # "frozen" (linear probe / frozen encoder), "partial" or "full"
    n_unfrozen_blocks=None,  # "partial" only. Default: 1/3 of the blocks (8 UNI2-h, 11 Virchow2)
    decoder="upernet",  # segmentation only: "upernet" or "light"
    rgb_skip=False,  # segmentation only: full-resolution pixel stem joined before the classifier
    norm_all_levels=True,  # LayerNorm on all 4 encoder levels
    grad_checkpointing=False,  # saves GPU memory when fine-tuning the encoder
    backbone_checkpoint=None,  # None = download from Hugging Face; or a local pytorch_model.bin
    encoder_lr=1e-5,  # encoder lr (head uses learning_rate)
    warmup_epochs=1,
    precision=None,  # Default: "bf16-mixed" (foundation models), "32-true" (CNNs)
    results_json=None,  # If set: evaluate the best-epoch weights on the validation set
    # (all metrics, HD95 included) and write config + metrics to this JSON file (seed studies)
):
    ########################################
    # Setting the variables
    ########################################
    IS_FM = model_name.lower() in FOUNDATION_MODELS
    if learning_rate is None:
        learning_rate = 1e-3 if IS_FM else 5e-4
    if precision is None:
        precision = "bf16-mixed" if IS_FM else "32-true"
    if IS_FM:
        model_name = model_name.lower()
        FM_CFG = FOUNDATION_MODELS[model_name]
        encoder_name = FM_CFG["encoder_name"]  # e.g. "virchow2_vith14" (for names / saving)
        if n_unfrozen_blocks is None:
            n_unfrozen_blocks = FM_CFG["n_unfrozen_blocks"]
        fm_kwargs = dict(
            checkpoint_path=backbone_checkpoint,
            hf_token=os.environ.get("HF_TOKEN"),
            freeze_mode=freeze_mode,
            n_unfrozen_blocks=n_unfrozen_blocks,
            grad_checkpointing=grad_checkpointing,
            norm_all_levels=norm_all_levels,
        )
        if task == "segmentation":
            fm_kwargs.update(decoder=decoder, rgb_skip=rgb_skip)
    else:
        fm_kwargs = {}

    # Init code
    SEED = seed
    WANDB_KEY = wandb_key
    WANDB = wandb_active

    # Hyperparameters
    BATCH_SIZE = batch_size
    MAX_EPOCHS = max_epochs
    LEARNING_RATE = learning_rate
    WEIGHT_DECAY = weight_decay

    # Model Related variables
    DATASET_TYPE = dataset_type

    if DATASET_TYPE == "artifact":
        NUM_CLASSES = 7
        PATH_TO_DATASET_CSV = "/media/general_storage6/jsmstorage/artifact_detection/datasets/tcga_artifact_dataset/mixed_quality_dataset/tcga_artifact_mixed_quality_pairs.csv"
    elif DATASET_TYPE == "target":
        NUM_CLASSES = 3
        PATH_TO_DATASET_CSV = "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/clean_with_target/tcga_clean_with_target.csv"
    elif DATASET_TYPE == "interpolai":
        NUM_CLASSES = 8
        PATH_TO_DATASET_CSV = "/media/general_storage6/jsmstorage/artifact_detection/datasets/JH_interpolAI/training_data/interpolai_training_1000x1000.csv"
    else:
        raise ValueError(
            "Invalid dataset type. Choose 'artifact', 'target', or 'interpolai'."
        )

    if task != "segmentation" and DATASET_TYPE != "artifact":
        raise ValueError(
            f"Task '{task}' is only implemented for DATASET_TYPE='artifact'."
        )

    arg_MODEL = model_name
    ENCODER_NAME = encoder_name

    # Training related variables
    LOSS_FUNC = loss_func
    PREFETCH_FACTOR = prefetch_factor
    NUM_WORKERS = num_workers
    if run_name is None and IS_FM:
        # Same names as codigo_beatriz/artifact_detection_fm.py, e.g.
        # segmentation_artifact_virchow2_504_partial11_dice_ce_loss_upernet
        freeze_tag = (
            f"{freeze_mode}{n_unfrozen_blocks}" if freeze_mode == "partial" else freeze_mode
        )
        run_name = f"{task}_{DATASET_TYPE}_{arg_MODEL}_{FM_CFG['input_size']}_{freeze_tag}_{LOSS_FUNC}"
        if task == "segmentation" and decoder != "light":
            run_name += f"_{decoder}"
        if task == "segmentation" and rgb_skip:
            run_name += "_rgbskip"
    RUN_NAME = (
        run_name or f"{task}_{DATASET_TYPE}_{arg_MODEL}_{ENCODER_NAME}_{LOSS_FUNC}"
    )
    DEVICE = list(devices)
    # Artifact and InterpolAI tiles are 1000x1000 -> validation split into 4 crops of 512x512.
    # Target tiles are already 512x512 (4 crops would just repeat each image 4 times).
    VAL_CROPS = DATASET_TYPE != "target"
    SAVE_MODEL = save_model

    # Setting the seed
    set_seed(SEED)
    pl.seed_everything(SEED)

    # Read the csv containing the image and mask paths for each example
    full_database = pd.read_csv(PATH_TO_DATASET_CSV, delimiter=",")

    # Split the dataset into training and validation sets (80% training, 20% validation)
    if DATASET_TYPE == "target":
        # tl-/tr-/bl-/br- files are crops of the same original tile -> keep them in the same split
        groups = full_database[full_database.columns[1]].map(
            lambda p: re.sub(r"^(tl|tr|bl|br)-", "", os.path.basename(p))
        )
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        train_idx, val_idx = next(splitter.split(full_database, groups=groups))
        training_df = full_database.iloc[train_idx]
        validation_df = full_database.iloc[val_idx]
    else:
        training_df, validation_df = train_test_split(
            full_database,
            test_size=0.2,  # 20% validation
            random_state=SEED,  # ensures reproducibility
            shuffle=True,
        )

    ######################################
    # If our training dataset is 1000 x 1000. This converts the validation set that into 512x512 images
    ######################################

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
    wandb_logger = None  # Default to None if WANDB is False

    if WANDB:
        print("Activating wandb")
        wandb_key = WANDB_KEY
        wandb.login(key=wandb_key)

    # Define wandb project name
    PROJECT_NAME = (
        "Hopkins segmentation" if task == "segmentation" else "Hopkins classification"
    )
    PROJECT_NAME = PROJECT_NAME + " " + DATASET_TYPE

    # Let Lightning handle the initialization
    wandb_logger = WandbLogger(
        project=PROJECT_NAME,
        name=f"{RUN_NAME}",
        tags=[arg_MODEL, freeze_mode] if IS_FM else [arg_MODEL],
        offline=False
        if WANDB
        else True,  # If WANDB is true, sends it all to wandb online
        config={
            "model": arg_MODEL,
            "task": task,
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "max_epochs": MAX_EPOCHS,
            "lr": LEARNING_RATE,
            "loss_function": LOSS_FUNC,
            "encoder": ENCODER_NAME,
            "weight_decay": WEIGHT_DECAY,
            "precision": precision,
            **(
                {
                    "encoder_lr": encoder_lr,
                    "warmup_epochs": warmup_epochs,
                    "input_size": FM_CFG["input_size"],
                    "freeze_mode": freeze_mode,
                    "n_unfrozen_blocks": n_unfrozen_blocks,
                    "decoder": decoder,
                    "rgb_skip": rgb_skip,
                    "norm_all_levels": norm_all_levels,
                }
                if IS_FM
                else {}
            ),
        },
    )

    # Segmentation mode
    if task == "segmentation":
        num_classes = NUM_CLASSES

        model = segmentation_model_selector(
            arg_MODEL,
            ENCODER_NAME,
            encoder_weights="imagenet",
            in_channels=3,
            num_classes=NUM_CLASSES,
            **fm_kwargs,
        )
    # Classification mode
    else:
        if task == "binary_classification":
            num_classes = 1  # Binary classification (artifact present or not)

        elif task == "multilabel_classification":
            num_classes = 5  # 5 artifact classes, besides background and tissue

        else:
            raise ValueError(
                "Invalid classification mode. Choose 'binary_classification' or 'multilabel_classification'."
            )

        # Select the classification model
        model = classification_model_selector(
            arg_MODEL,
            encoder_name=ENCODER_NAME,
            in_channels=3,
            num_classes=num_classes,
            **fm_kwargs,
        )

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_trainable:,} / {n_total:,}")

    # Build the data module
    data_module = TCGADataModule(
        train_df=training_df,
        val_df=validation_df,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
        task=task,
        classes=num_classes,
        dataset_type=DATASET_TYPE,
    )

    # Build the training loop
    lit_model = LitSegModel(
        model=model,
        num_classes=num_classes,
        lr=LEARNING_RATE,
        loss_fn=LOSS_FUNC,
        weight_decay=WEIGHT_DECAY,
        task=task,
        wandb_active=WANDB,
        dataset_type=DATASET_TYPE,
        hd95_in_validation=hd95_in_validation,
        encoder_lr=encoder_lr if IS_FM else None,
        warmup_epochs=warmup_epochs,
    )

    # No wandb_logger.watch(): logging histograms of every weight/gradient every 10 steps
    # made training several times slower (main process CPU bound, GPU idle).

    # Fit the model to the data
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=DEVICE,  # Use GPU
        max_epochs=MAX_EPOCHS,
        precision=precision,
        log_every_n_steps=25,
        logger=wandb_logger,
        callbacks=[LearningRateMonitor(logging_interval="step")] if IS_FM else None,
    )

    start_time = time.time()
    trainer.fit(lit_model, datamodule=data_module)
    train_minutes = (time.time() - start_time) / 60

    # Metrics of the last validation epoch (returned to the launcher)
    results = {
        k: v.item() if torch.is_tensor(v) else v
        for k, v in trainer.callback_metrics.items()
    }
    results["run_name"] = RUN_NAME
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
    if SAVE_MODEL:
        base_path = "/media/general_storage6/jsmstorage/artifact_detection/saved_models"

        # Define the path to save the models
        if task == "segmentation":
            if DATASET_TYPE == "artifact":
                save_path = base_path + f"/artifact_segmentation_models/{RUN_NAME}.pth"

            elif DATASET_TYPE == "target":
                save_path = base_path + f"/baseline_target_models/{RUN_NAME}.pth"

            elif DATASET_TYPE == "interpolai":
                save_path = base_path + f"/baseline_interpolai_models/{RUN_NAME}.pth"

            else:
                raise ValueError(
                    "Dataset_type not implemented. Choose target or artifact."
                )

        elif task == "binary_classification":
            save_path = base_path + f"/detection_models/{RUN_NAME}_binary.pth"

        elif task == "multilabel_classification":
            save_path = base_path + f"/detection_models/{RUN_NAME}_multilabel.pth"
        else:
            raise Exception("For this task, model saving was not implemented.")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state_dict,
                "model_type": arg_MODEL,
                "num_classes": num_classes,
                "encoder_name": ENCODER_NAME,
                "best_epoch": lit_model.best_epoch,
                "best_metric": lit_model.best_metric_name,
                "best_score": lit_model.best_score,
                # Foundation models: needed to rebuild the model before loading the weights
                **(
                    {
                        "task": task,
                        "freeze_mode": freeze_mode,
                        "n_unfrozen_blocks": n_unfrozen_blocks,
                        "decoder": decoder,
                        "rgb_skip": rgb_skip,
                        "norm_all_levels": norm_all_levels,
                        "input_size": FM_CFG["input_size"],
                    }
                    if IS_FM
                    else {}
                ),
            },
            save_path,
        )
        print(f"Model (best epoch) saved to {save_path}")

    results["save_path"] = save_path
    results["train_minutes"] = train_minutes

    # Final evaluation of the best epoch (for seed studies): the "test_*" metrics are all the
    # validation metrics computed with the best-epoch weights (segmentation: HD95 included)
    if results_json is not None:
        model.load_state_dict(best_state_dict)
        test_metrics = trainer.test(lit_model, datamodule=data_module, verbose=False)[0]
        results.update({k: float(v) for k, v in test_metrics.items()})

        record = {
            "run_name": RUN_NAME,
            "task": task,
            "dataset_type": DATASET_TYPE,
            "model": arg_MODEL,
            "encoder": ENCODER_NAME,
            "freeze_mode": freeze_mode if IS_FM else None,
            "loss_func": LOSS_FUNC,
            "lr": LEARNING_RATE,
            "encoder_lr": encoder_lr if IS_FM else None,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "seed": SEED,
            "best_epoch": lit_model.best_epoch,
            "best_metric": lit_model.best_metric_name,
            "train_minutes": train_minutes,
            "metrics": {k: float(v) for k, v in test_metrics.items()},
        }
        os.makedirs(os.path.dirname(os.path.abspath(results_json)), exist_ok=True)
        tmp_path = results_json + ".tmp"  # written in one go: a crash never leaves half a file
        with open(tmp_path, "w") as f:
            json.dump(record, f, indent=2)
        os.replace(tmp_path, results_json)
        print(f"Results saved to {results_json}")

    # Always close the run (the offline logger also opens one). Otherwise, when run_training
    # is called several times in the same process, the next WandbLogger reuses this run.
    wandb.finish()

    # Free GPU memory before the next configuration
    del trainer, lit_model, model, data_module
    torch.cuda.empty_cache()

    return results


if __name__ == "__main__":
    # Command line arguments (used by launch_artifact_runs.py). Without arguments, the defaults are used.
    parser = argparse.ArgumentParser(
        description="Train artifact detection / segmentation models"
    )
    parser.add_argument(
        "--task",
        default="segmentation",
        choices=["segmentation", "binary_classification", "multilabel_classification"],
    )
    parser.add_argument(
        "--dataset_type",
        default="interpolai",
        choices=["artifact", "target", "interpolai"],
    )
    parser.add_argument(
        "--arg_model",
        default="deeplab",
        help="unet, unetpp, deeplab, efficientunetpp, segformer, efficientnet, resnet, uni2h, virchow2",
    )
    parser.add_argument("--encoder_name", default="resnet50")
    parser.add_argument(
        "--loss_func",
        default=None,
        help="default: dice_ce_loss (segmentation), BCE_logits (classification)",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_epochs", type=int, default=20)
    parser.add_argument(
        "--lr", type=float, default=None, help="default: 5e-4 (CNNs), 1e-3 (uni2h / virchow2)"
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--wandb", action="store_true", help="log online to wandb")
    parser.add_argument(
        "--no_save", action="store_true", help="do not save the final model"
    )
    parser.add_argument(
        "--no_hd95_val", action="store_true", help="HD95 only in test, not every epoch"
    )
    # Foundation models only (--arg_model uni2h / virchow2)
    fm = parser.add_argument_group("foundation models (uni2h / virchow2)")
    fm.add_argument("--freeze_mode", default="full", choices=["frozen", "partial", "full"])
    fm.add_argument(
        "--n_unfrozen_blocks",
        type=int,
        default=None,
        help="partial only (default: 8 for uni2h, 11 for virchow2)",
    )
    fm.add_argument("--decoder", default="upernet", choices=["upernet", "light"])
    fm.add_argument("--rgb_skip", action="store_true")
    fm.add_argument(
        "--no_norm_all_levels",
        action="store_true",
        help="LayerNorm only on the last encoder level",
    )
    fm.add_argument("--grad_checkpointing", action="store_true")
    fm.add_argument(
        "--backbone_checkpoint",
        default=None,
        help="local pytorch_model.bin (default: download from Hugging Face)",
    )
    fm.add_argument("--encoder_lr", type=float, default=1e-5)
    fm.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument(
        "--results_json",
        default=None,
        help="evaluate the best epoch on the validation set and write the metrics to this JSON file",
    )
    parser.add_argument(
        "--precision",
        default=None,
        help="default: bf16-mixed (uni2h / virchow2), 32-true (CNNs)",
    )
    args = parser.parse_args()

    if args.loss_func is None:
        args.loss_func = (
            "dice_ce_loss" if args.task == "segmentation" else "BCE_logits"
        )

    run_training(
        task=args.task,
        dataset_type=args.dataset_type,
        model_name=args.arg_model,
        encoder_name=args.encoder_name,
        loss_func=args.loss_func,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        wandb_active=args.wandb,
        devices=[args.device],
        num_workers=args.num_workers,
        save_model=not args.no_save,
        run_name=args.run_name,
        hd95_in_validation=not args.no_hd95_val,
        freeze_mode=args.freeze_mode,
        n_unfrozen_blocks=args.n_unfrozen_blocks,
        decoder=args.decoder,
        rgb_skip=args.rgb_skip,
        norm_all_levels=not args.no_norm_all_levels,
        grad_checkpointing=args.grad_checkpointing,
        backbone_checkpoint=args.backbone_checkpoint,
        encoder_lr=args.encoder_lr,
        warmup_epochs=args.warmup_epochs,
        precision=args.precision,
        results_json=args.results_json,
    )
