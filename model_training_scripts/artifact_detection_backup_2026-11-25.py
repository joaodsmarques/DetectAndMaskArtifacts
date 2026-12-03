"""
This code supports segmentation of the 7 class artifact dataset, binary detection and multilabel detection.
It also supports the special case of training a baseline model for artificial target detection.
"""

import os
import random
import sys

import albumentations as A
import cv2
import lightning as pl
import numpy as np
import pandas as pd
import torch
import wandb
from albumentations.pytorch import ToTensorV2
from lightning.pytorch.loggers import WandbLogger
from monai.losses import DiceCELoss, DiceLoss, FocalLoss
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryF1Score,
    MulticlassAccuracy,
    MultilabelAccuracy,
    MultilabelAUROC,
    MultilabelF1Score,
)
from torchmetrics.segmentation import GeneralizedDiceScore, MeanIoU

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models import classification_model_selector, segmentation_model_selector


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
            raise ValueError("dataset_type must be 'artifact' or 'target'.")

        return image, mask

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
        elif self.task == "binary_classification" and self.classes == 7:
            # Check if any artifact classes (1,2,3,4,5) are present
            # mask values after transform are 0-6 (tissue, fold, dark spot, pen marker, edge/bubble, out of focus, background)
            artifact_ratio = ((mask > 0) & (mask < 6)).float().mean()
            label = (
                artifact_ratio > 0.005
            ).long()  # It is considered an image with artifacts if at least 0.5% of the image is covered by artifacts (this threshold can be tuned)

            return image, label

        # Check artifact classes above a certain ratio
        elif self.task == "multilabel_classification" and self.classes == 7:
            artifact_classes = torch.tensor([1, 2, 3, 4, 5])

            # Minimum fraction of image that must be covered by the class
            # Example: 0.005 = 0.5% of pixels
            artifact_ratio_threshold = 0.005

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
                "Invalid task type or task n_classes combination. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'."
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
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False,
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
    ):
        """
        model: your segmentation network
        num_classes: number of mask classes (0–6)
        """
        super().__init__()
        self.model = model
        self.lr = lr
        self.num_classes = num_classes
        self.task = task
        self.wandb_active = wandb_active
        self.loss_fn_name = loss_fn
        self.weight_decay = weight_decay

        # Classes excluded from mean IoU, mean Dice and macro accuracy
        # (still trained on and still shown in the per-class printout)
        if dataset_type == "interpolai":
            self.metric_ignore_classes = [7]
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

            # Per-class outputs, averaged over metric_keep_classes at epoch end
            self.val_acc = MulticlassAccuracy(
                num_classes=self.num_classes, average=None
            )
            self.val_iou = MeanIoU(
                num_classes=self.num_classes, input_format="index", per_class=True
            )
            self.val_dice = GeneralizedDiceScore(
                num_classes=self.num_classes,
                input_format="index",
                weight_type="simple",
                per_class=True,
            )

        # Task is binary classification
        elif task == "binary_classification":
            if loss_fn == "focal_loss":
                self.loss_fn = BinaryFocalLoss(gamma=2.0, alpha=0.35)
            elif loss_fn == "BCE_logits":
                self.loss_fn = nn.BCEWithLogitsLoss()
            else:
                raise ValueError(
                    "Invalid loss function name for classification. Choose 'BCE_logits' or 'focal_loss'."
                )

            self.val_acc = BinaryAccuracy()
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
            self.val_acc.update(preds, targets)
            self.val_auc.update(probs, targets)
            self.val_f1.update(preds, targets)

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

            # Compute accuracy, iou and dice
            preds = logits.argmax(dim=1)

            self.val_acc.update(preds, mask)
            self.val_iou.update(preds, mask)
            self.val_dice.update(preds, mask)

            # Per-class metrics: TP, pred_counts, gt_counts
            correct_mask = preds == mask
            correct_classes = mask[correct_mask]
            tp = torch.bincount(
                correct_classes.flatten(), minlength=self.num_classes
            ).float()
            pred_counts = torch.bincount(
                preds.flatten(), minlength=self.num_classes
            ).float()
            gt_counts = torch.bincount(
                mask.flatten(), minlength=self.num_classes
            ).float()

            # Log each class with sum reduction
            for i in range(self.num_classes):
                self.log(
                    f"_tp_{i}", tp[i], on_step=False, on_epoch=True, reduce_fx="sum"
                )
                self.log(
                    f"_pred_{i}",
                    pred_counts[i],
                    on_step=False,
                    on_epoch=True,
                    reduce_fx="sum",
                )
                self.log(
                    f"_gt_{i}",
                    gt_counts[i],
                    on_step=False,
                    on_epoch=True,
                    reduce_fx="sum",
                )

            #######################################################################################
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
            self.val_acc.update(preds, targets)
            self.val_auc.update(probs, targets)
            self.val_f1.update(preds, targets)

            # Classification loss
            loss = self.loss_fn(logits, label)

        # Task is segmentation
        elif self.task == "segmentation":
            img, mask = batch  # mask shape (B, H, W)
            logits = self.forward(img)  # shape (B, num_classes, H, W)

            # Compute accuracy, iou and dice
            preds = logits.argmax(dim=1)

            self.val_acc.update(preds, mask)
            self.val_iou.update(preds, mask)
            self.val_dice.update(preds, mask)

            # Per-class metrics: TP, pred_counts, gt_counts
            correct_mask = preds == mask
            correct_classes = mask[correct_mask]
            tp = torch.bincount(
                correct_classes.flatten(), minlength=self.num_classes
            ).float()
            pred_counts = torch.bincount(
                preds.flatten(), minlength=self.num_classes
            ).float()
            gt_counts = torch.bincount(
                mask.flatten(), minlength=self.num_classes
            ).float()

            # Log each class with sum reduction
            for i in range(self.num_classes):
                self.log(
                    f"_tp_{i}", tp[i], on_step=False, on_epoch=True, reduce_fx="sum"
                )
                self.log(
                    f"_pred_{i}",
                    pred_counts[i],
                    on_step=False,
                    on_epoch=True,
                    reduce_fx="sum",
                )
                self.log(
                    f"_gt_{i}",
                    gt_counts[i],
                    on_step=False,
                    on_epoch=True,
                    reduce_fx="sum",
                )

            #######################################################################################
        else:
            raise ValueError(
                "Invalid task type. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'."
            )

    # Just for wandb to get the metrics at the end of each epoch
    def on_validation_epoch_end(self):

        print(f"\n--- Epoch {self.current_epoch} Per-Class Metrics ---")

        # Compute and print per-class Dice and Recall
        if self.task == "segmentation":
            keep = self.metric_keep_classes
            acc = self.val_acc.compute()[keep].nanmean()
            iou = self.val_iou.compute()[keep].nanmean()
            dice = self.val_dice.compute()[keep].nanmean()

            self.log("val_acc_epoch", acc, prog_bar=True)
            self.log("val_iou_epoch", iou, prog_bar=True)
            self.log("val_dice_epoch", dice, prog_bar=True)

            self.val_acc.reset()
            self.val_iou.reset()
            self.val_dice.reset()

            for i in range(self.num_classes):
                tp = self.trainer.callback_metrics.get(f"_tp_{i}", 0)
                pred = self.trainer.callback_metrics.get(f"_pred_{i}", 0)
                gt = self.trainer.callback_metrics.get(f"_gt_{i}", 0)

                # If both are 0, set Dice and Recall to 1.0 (perfect match with no presence of class)
                if gt.item() == 0 and pred.item() == 0:
                    class_dice = 1.0  # Perfect match (neither ground truth nor prediction present)
                    class_recall = 1.0
                else:
                    class_dice = 2 * tp / (pred + gt + 1e-8)
                    class_recall = tp / (gt + 1e-8)

                class_name = (
                    self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
                )
                print(
                    f"  {class_name}: Dice={class_dice:.4f}, Recall={class_recall:.4f}"
                )

            print(
                f"  Accuracy: {acc.item():.4f}, IOU: {iou.item():.4f}, Dice: {dice.item():.4f}"
            )

        elif self.task == "binary_classification":
            acc = self.val_acc.compute()
            auc = self.val_auc.compute()
            f1 = self.val_f1.compute()

            self.log("val_acc_epoch", acc, prog_bar=True)
            self.log("val_auc_epoch", auc, prog_bar=True)
            self.log("val_f1_epoch", f1, prog_bar=True)

            self.val_acc.reset()
            self.val_auc.reset()
            self.val_f1.reset()

            print(
                f"  Accuracy: {acc.item():.4f}, AUC: {auc.item():.4f}, F1 Score: {f1.item():.4f}"
            )

        elif self.task == "multilabel_classification":
            acc_per_class = self.val_acc.compute()
            auc_per_class = self.val_auc.compute()
            f1_per_class = self.val_f1.compute()

            for i, class_name in enumerate(self.multilabel_class_names):
                self.log(f"val_acc_{class_name}", acc_per_class[i], prog_bar=False)
                self.log(f"val_auc_{class_name}", auc_per_class[i], prog_bar=False)
                self.log(f"val_f1_{class_name}", f1_per_class[i], prog_bar=False)

                print(
                    f"  {class_name}: "
                    f"Acc={acc_per_class[i].item():.4f}, "
                    f"AUC={auc_per_class[i].item():.4f}, "
                    f"F1={f1_per_class[i].item():.4f}"
                )

            self.log("val_acc_macro", acc_per_class.mean(), prog_bar=True)
            self.log("val_auc_macro", torch.nanmean(auc_per_class), prog_bar=True)
            self.log("val_f1_macro", f1_per_class.mean(), prog_bar=True)

            self.val_acc.reset()
            self.val_auc.reset()
            self.val_f1.reset()

        else:
            raise Exception("Chosen task was not implemented.")

    def on_test_epoch_end(self):

        print(f"\n--- Epoch {self.current_epoch} Per-Class Metrics ---")

        # Compute and print per-class Dice and Recall
        if self.task == "segmentation":
            keep = self.metric_keep_classes
            acc = self.val_acc.compute()[keep].nanmean()
            iou = self.val_iou.compute()[keep].nanmean()
            dice = self.val_dice.compute()[keep].nanmean()

            self.log("val_acc_epoch", acc, prog_bar=True)
            self.log("val_iou_epoch", iou, prog_bar=True)
            self.log("val_dice_epoch", dice, prog_bar=True)

            self.val_acc.reset()
            self.val_iou.reset()
            self.val_dice.reset()

            for i in range(self.num_classes):
                tp = self.trainer.callback_metrics.get(f"_tp_{i}", 0)
                pred = self.trainer.callback_metrics.get(f"_pred_{i}", 0)
                gt = self.trainer.callback_metrics.get(f"_gt_{i}", 0)

                # If both are 0, set Dice and Recall to 1.0 (perfect match with no presence of class)
                if gt.item() == 0 and pred.item() == 0:
                    class_dice = 1.0  # Perfect match (neither ground truth nor prediction present)
                    class_recall = 1.0
                else:
                    class_dice = 2 * tp / (pred + gt + 1e-8)
                    class_recall = tp / (gt + 1e-8)

                class_name = (
                    self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
                )
                print(
                    f"  {class_name}: Dice={class_dice:.4f}, Recall={class_recall:.4f}"
                )

            print(
                f"  Accuracy: {acc.item():.4f}, IOU: {iou.item():.4f}, Dice: {dice.item():.4f}"
            )

        elif self.task == "binary_classification":
            acc = self.val_acc.compute()
            auc = self.val_auc.compute()
            f1 = self.val_f1.compute()

            self.log("val_acc_epoch", acc, prog_bar=True)
            self.log("val_auc_epoch", auc, prog_bar=True)
            self.log("val_f1_epoch", f1, prog_bar=True)

            self.val_acc.reset()
            self.val_auc.reset()
            self.val_f1.reset()

            print(
                f"  Accuracy: {acc.item():.4f}, AUC: {auc.item():.4f}, F1 Score: {f1.item():.4f}"
            )

        elif self.task == "multilabel_classification":
            acc_per_class = self.val_acc.compute()
            auc_per_class = self.val_auc.compute()
            f1_per_class = self.val_f1.compute()

            for i, class_name in enumerate(self.multilabel_class_names):
                self.log(f"val_acc_{class_name}", acc_per_class[i], prog_bar=False)
                self.log(f"val_auc_{class_name}", auc_per_class[i], prog_bar=False)
                self.log(f"val_f1_{class_name}", f1_per_class[i], prog_bar=False)

                print(
                    f"  {class_name}: "
                    f"Acc={acc_per_class[i].item():.4f}, "
                    f"AUC={auc_per_class[i].item():.4f}, "
                    f"F1={f1_per_class[i].item():.4f}"
                )

            self.log("val_acc_macro", acc_per_class.mean(), prog_bar=True)
            self.log("val_auc_macro", torch.nanmean(auc_per_class), prog_bar=True)
            self.log("val_f1_macro", f1_per_class.mean(), prog_bar=True)

            self.val_acc.reset()
            self.val_auc.reset()
            self.val_f1.reset()

        else:
            raise Exception("Chosen task was not implemented.")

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
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        return optimizer


# MAIN CODE
if __name__ == "__main__":
    ########################################
    # Setting the variables
    ########################################
    # Init code
    SEED = 42
    WANDB_KEY = "af533223d30eb23340ea3ff6687286eb3dafa6b2"
    WANDB = False

    # Hyperparameters
    BATCH_SIZE = 8
    MAX_EPOCHS = 20
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-4  # L2 regularization strength

    # Model Related variables
    task = "segmentation"  # Choose between "segmentation", "binary_classification", or "multilabel_classification"
    DATASET_TYPE = "interpolai"  # "artifact - 7", "target" or "interpolai"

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

    arg_MODEL = (
        "deeplab"  # Choose between "unet", "deeplab", "efficientunetpp", or "segformer"
    )

    ENCODER_NAME = "resnet50"  # Choose the encoder name for unet and unet++ (e.g. "resnet34", "timm-efficientnet-b6", etc.)

    # Training related variables
    LOSS_FUNC = "dice_ce_loss"  # Choose between "cross_entropy", "focal_loss", "dice_loss", or "dice_ce_loss"
    PREFETCH_FACTOR = 2  # Number of batches to prefetch for DataLoader
    NUM_WORKERS = 8
    RUN_NAME = f"{task}_{DATASET_TYPE}_{arg_MODEL}_{ENCODER_NAME}_{LOSS_FUNC}"
    DEVICE = [0]
    VAL_CROPS = True  # if we need to convert validation into 512x512 pieces
    SAVE_MODEL = True

    # Setting the seed
    set_seed(SEED)
    pl.seed_everything(SEED)

    # Read the csv containing the image and mask paths for each example
    full_database = pd.read_csv(PATH_TO_DATASET_CSV, delimiter=",")

    # Split the dataset into training and validation sets (80% training, 20% validation)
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
        tags=[arg_MODEL],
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
            arg_MODEL, encoder_name=ENCODER_NAME, in_channels=3, num_classes=num_classes
        )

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
    )

    if WANDB:
        wandb_logger.watch(lit_model.model, log="all", log_freq=10)

    # Fit the model to the data
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=DEVICE,  # Use GPU
        max_epochs=MAX_EPOCHS,
        log_every_n_steps=25,
        logger=wandb_logger,
    )

    trainer.fit(lit_model, datamodule=data_module)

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

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_type": arg_MODEL,
                "num_classes": num_classes,
                "encoder_name": ENCODER_NAME,
            },
            save_path,
        )

    if WANDB:
        wandb.finish()
