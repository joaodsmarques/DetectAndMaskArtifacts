'''
Pipeline used for segmenting the targets.~
It looks at an image either normal or with artifacts and trains a model to predict 3 classes:
- 0 for Background
- 1 for Tissue
- 2 for Target
'''

import os
import sys
from tqdm import tqdm

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt

import lightning as pl
from lightning.pytorch.loggers import WandbLogger
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from torch.utils.data import DataLoader,Dataset
from torchvision import models
from torchvision.models import EfficientNet_B4_Weights, EfficientNet_B5_Weights
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from torchmetrics.classification import MultilabelAccuracy, MultilabelAUROC, BinaryAccuracy, BinaryAUROC, BinaryF1Score
from sklearn.model_selection import train_test_split

import random

from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.segmentation import MeanIoU, GeneralizedDiceScore
from efficientunetplusplus import EfficientUnetPlusPlus
import wandb
from monai.losses import DiceLoss, DiceCELoss, FocalLoss

#Set the same seed for all the generators
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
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


#Dataset class for TCGA artifact detection
class TCGA_Artifact_Detection(Dataset):
    
    def __init__(self, df_dataset, classes=7, mode="training", task = "segmentation", just_artifact = False, get_names = False):
        
        self.database = df_dataset
        self.mode = mode
        self.just_artifact = just_artifact
        self.get_names = get_names

        # Normalize images
        self.train_transform = A.Compose([
            #Spatial transformations
            A.OneOf([
                A.HorizontalFlip(p=1.0),
                A.VerticalFlip(p=1.0),
            ], p=0.5),
            A.Rotate(limit=90, border_mode=0, mask_value=7, p=0.7),

            # ensure crop always works
            A.PadIfNeeded(min_height=512, min_width=512,
                        border_mode=0, mask_value=7),

            # 3. Color & Stain Variability
            A.RandomBrightnessContrast(-0.1, 0.1, p = 0.3),
            A.OneOf([
                A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=10, p=0.5),
                A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, p=0.5),
                A.RGBShift(10,10,10)
            ], p=0.4),

            # Albumentations normalization following imagenet values
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0),

            ToTensorV2(),
        ])

        #Normalize validation images
        self.val_transform = A.Compose([
            #A.PadIfNeeded(min_height=512, min_width=512,
            #            border_mode=0, mask_value=7),
            #A.CenterCrop(height=512, width=512, p=1.0),

            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0),

            ToTensorV2(),
        ])

        # Column 1 = mask paths
        # Column 2 = tile paths
        self.mask_path = df_dataset[df_dataset.columns[1]]
        self.tile_path = df_dataset[df_dataset.columns[2]]

        #Number of classes in total on masks
        self.classes = classes

        #Task can be segmentation or classification
        self.task = task
    
    def transform(self, image, mask):

        # Convert PIL to numpy
        image = np.array(image)
        mask  = np.array(mask)

        # ------------------------------
        # Apply augmentations
        # ------------------------------
        if self.mode == "training":
            augmented = self.train_transform(image=image, mask=mask)
        else:
            augmented = self.val_transform(image=image, mask=mask)

        image = augmented["image"]       # torch tensor CHW float32 normalized
        mask  = augmented["mask"]        # torch tensor H×W integer mask (0–255)

        #Make classes from 0 to 6 instead of 1 to 7
        #print(torch.unique(mask))

        if self.just_artifact:
            mask[mask == 6] = 0 # Set background to 0
        return image, mask

    #Get number of samples of the dataset
    def __len__(self):
        return len(self.mask_path)
    
    #Get a random sample of the dataset
    def __getitem__(self, idx):

        image = cv2.imread(self.tile_path[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # cv2 loads in BGR, we need RGB

        mask = cv2.imread(self.mask_path[idx], cv2.IMREAD_GRAYSCALE)

        # Visualize the images and masks
        #visualize_tile_mask(image, mask, alpha=0.45)
        
        # Applies transformations and checks inside if everything is ok
        image, mask = self.transform(image, mask)

        if self.task == "segmentation":
            #visualize_tensor_tile_and_mask(image, mask, alpha=0.45)
            #input("Press Enter to continue...")  # Pause after visualization
            if self.get_names:
                return image, mask, self.tile_path[idx], self.mask_path[idx]
            else:
                return image, mask
        
        #task is binary_classification
        elif self.task == "binary_classification":
            # Check if any artifact classes (1,2,3,4,5) are present
            # mask values after transform are 0-6 (tissue, fold, dark spot, pen marker, edge/bubble, out of focus, background)
            artifact_ratio = ((mask > 0) & (mask < 6)).float().mean()
            label = (artifact_ratio > 0.005).long() # It is considered an image with artifacts if at least 0.5% of the image is covered by artifacts (this threshold can be tuned)
            
            return image, label
        
        #task is multilabel_classification
        elif self.task == "multilabel_classification":
            # Create a multi-label vector for artifact classes
            artifact_classes = torch.tensor([1, 2, 3, 4, 5]) 
            labels = torch.zeros(len(artifact_classes), dtype=torch.float32)

            for i, cls in enumerate(artifact_classes):
                if torch.any(mask == cls):
                    labels[i] = 1.0

            return image, labels
        
        #task is not valid
        else:
            raise ValueError("Invalid task type. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'.")
        
    #Get the target names of the dataset
    def get_dataset_targets(self):
        return {
            1: "Tissue",
            2: "Fold",
            3: "Dark Spot and Foreign Object",
            4: "Pen Marker",
            5: "Edge and Air Bubble",
            6: "Out of Focus",
            7: "Background"  
        }
    

class TCGADataModule(pl.LightningDataModule):
    def __init__(self, train_df, val_df,task = "segmentation", batch_size=8, num_workers=4,prefetch_factor = 2, just_artifact = False, get_names = False):
        super().__init__()
        self.train_df = train_df
        self.val_df = val_df
        self.task = task
        self.just_artifact = just_artifact
        self.train_df = self.train_df.reset_index(drop=True)
        self.val_df   = self.val_df.reset_index(drop=True)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor if self.num_workers > 0 else None
        self.get_names = get_names

    def setup(self, stage=None):
        self.train_dataset = TCGA_Artifact_Detection(self.train_df, mode="training", task=self.task, just_artifact=self.just_artifact, get_names = self.get_names)
        self.val_dataset   = TCGA_Artifact_Detection(self.val_df,   mode="validation", task = self.task, just_artifact=self.just_artifact, get_names = self.get_names)
        self.test_dataset = self.val_dataset # The test will for now be the validation set

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            prefetch_factor = self.prefetch_factor,
            persistent_workers=True,
            pin_memory=True,
            drop_last=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    

# Training loop class using PyTorch Lightning
class LitSegModel(pl.LightningModule):
    def __init__(self, model, num_classes=7, lr=1e-3, loss_fn = "cross_entropy",weight_decay = 1e-3, task = "segmentation", wandb_active = False):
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

        # Class names for printing
        self.class_names = ["Background","Tissue", "Target"]

        # Define loss function
        if task == "segmentation":

            # Choice of loss function for segmentation
            if loss_fn == "cross_entropy":
                self.loss_fn = nn.CrossEntropyLoss()
            elif loss_fn == "focal_loss":
                self.loss_fn = FocalLoss(
                    to_onehot_y=True,
                    gamma=2.0,
                    #weight=torch.tensor([0.1, 0.6, 0.6, 0.6, 0.6, 0.6, 0.2])
                )
            elif loss_fn == "dice_loss":
                self.loss_fn = DiceLoss(
                    to_onehot_y=True,   # converts (B,1,H,W) class indices → one-hot
                    softmax=True,       # applies softmax to logits
                )
            elif loss_fn == "dice_ce_loss":
                self.loss_fn = DiceCELoss(
                    to_onehot_y=True,
                    softmax=True,
                    lambda_dice=0.6,
                    lambda_ce=0.4
                )
            else:
                raise ValueError("Invalid loss function name. Choose 'cross_entropy' or 'focal_loss'.")
            
            self.val_acc = MulticlassAccuracy(num_classes=self.num_classes, average="macro")
            self.val_iou = MeanIoU(num_classes=self.num_classes)
            self.val_dice = GeneralizedDiceScore(num_classes=self.num_classes, input_format="index")

        #Task is binary classification
        elif task == "binary_classification":
            
            if loss_fn == "focal_loss":
                self.loss_fn = BinaryFocalLoss(gamma = 2.0, alpha=0.35)
            elif loss_fn == "BCE_logits":
                self.loss_fn = nn.BCEWithLogitsLoss()
            else:
                raise ValueError("Invalid loss function name for classification. Choose 'BCE_logits' or 'focal_loss'.")

            self.val_acc = BinaryAccuracy()
            self.val_auc = BinaryAUROC()
            self.val_f1 = BinaryF1Score()

        #Task is multilabel classification
        elif task == "multilabel_classification":
            self.loss_fn = nn.BCEWithLogitsLoss()
            self.val_acc = MultilabelAccuracy(num_labels=5, threshold=0.5)
            self.val_auc = MultilabelAUROC(num_labels=5)
        
        else:
            raise ValueError("Invalid task type. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'.")

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):

        if self.task == "binary_classification" or self.task == "multilabel_classification":
            img, label = batch   # label shape (B,)
            logits = self.forward(img)  # shape (B, num_classes)

            if self.task == "binary_classification":
                label = label.float()
                logits = logits.squeeze(1)  # shape (B) - the network outputs (B,1)
    
            loss = self.loss_fn(logits, label)

        # Task is segmentation
        else: 
            img, mask = batch   # mask shape (B, H, W)
            mask = mask.long() # Ensure mask is of type long for loss function
            logits = self.forward(img)  # shape (B, num_classes, H, W)

            loss = self.loss_fn(logits, mask.unsqueeze(1)) #Monai requires (B,1,H,W)
        
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        
        if self.task == "binary_classification" or self.task == "multilabel_classification":
            img, label = batch   # label shape (B,)
            logits = self.forward(img)  # shape (B, num_classes)

            if self.task == "binary_classification":
                label = label.float()
                logits = logits.squeeze(1)  # shape (B,)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()

                acc = self.val_acc(preds, label.int())
                auc = self.val_auc(probs, label.int())
                f1 = self.val_f1(preds, label.int())

                self.log("val_acc", acc, on_epoch=True, prog_bar=True)
                self.log("val_auc", auc, on_epoch=True, prog_bar=True)
                self.log("val_f1", f1, on_epoch=True, prog_bar=True)

            #multilabel classification
            else:
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()

                acc = self.val_acc(preds, label.int())
                auc = self.val_auc(probs, label.int())
                f1 = self.val_f1(preds, label.int())
                self.log("val_acc", acc,on_step=False, on_epoch=True, prog_bar=True)
                self.log("val_auc", auc, on_step=False, on_epoch=True, prog_bar=True)
                self.log("val_f1", f1, on_epoch=True, prog_bar=True)

            #Classification loss
            loss = self.loss_fn(logits, label)

        # Task is segmentation
        elif self.task == "segmentation": 
            img, mask = batch   # mask shape (B, H, W)
            mask = mask.long() # Ensure mask is of type long for loss function
            logits = self.forward(img)  # shape (B, num_classes, H, W)

            loss = self.loss_fn(logits, mask.unsqueeze(1)) 

            # Compute accuracy, iou and dice
            preds = logits.argmax(dim=1)
            self.val_acc(preds, mask)
            self.val_iou(preds, mask)
            self.val_dice(preds, mask)
            self.log("val_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
            self.log("val_iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)
            self.log("val_dice", self.val_dice, on_step=False, on_epoch=True, prog_bar=True)

            # Per-class metrics: TP, pred_counts, gt_counts
            correct_mask = preds == mask
            correct_classes = mask[correct_mask]
            tp = torch.bincount(correct_classes.flatten(), minlength=self.num_classes).float()
            pred_counts = torch.bincount(preds.flatten(), minlength=self.num_classes).float()
            gt_counts = torch.bincount(mask.flatten(), minlength=self.num_classes).float()

            # Log each class with sum reduction
            for i in range(self.num_classes):
                self.log(f"_tp_{i}", tp[i], on_step=False, on_epoch=True, reduce_fx="sum")
                self.log(f"_pred_{i}", pred_counts[i], on_step=False, on_epoch=True, reduce_fx="sum")
                self.log(f"_gt_{i}", gt_counts[i], on_step=False, on_epoch=True, reduce_fx="sum")

            #######################################################################################
        else:
            raise ValueError("Invalid task type. Choose 'segmentation', 'binary_classification', or 'multilabel_classification'.")
        
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    # Test loop, to use as Trainer.test(model, datamodule) 
    def test_step(self, batch, batch_idx):
        img, mask = batch
        mask = mask.long()

        logits = self.forward(img)
        preds = logits.argmax(dim=1)

        # Metrics
        self.val_acc(preds, mask)
        self.val_iou(preds, mask)
        self.val_dice(preds, mask)

        self.log("test_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test_iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test_dice", self.val_dice, on_step=False, on_epoch=True, prog_bar=True)

        # Per-class stats (same as validation)
        correct_mask = preds == mask
        correct_classes = mask[correct_mask]

        tp = torch.bincount(correct_classes.flatten(), minlength=self.num_classes).float()
        pred_counts = torch.bincount(preds.flatten(), minlength=self.num_classes).float()
        gt_counts = torch.bincount(mask.flatten(), minlength=self.num_classes).float()

        for i in range(self.num_classes):
            self.log(f"_tp_{i}", tp[i], on_step=False, on_epoch=True, reduce_fx="sum")
            self.log(f"_pred_{i}", pred_counts[i], on_step=False, on_epoch=True, reduce_fx="sum")
            self.log(f"_gt_{i}", gt_counts[i], on_step=False, on_epoch=True, reduce_fx="sum")

    #Just for wandb to get the metrics at the end of each epoch
    def on_validation_epoch_end(self):

        # Compute and print per-class Dice and Recall
        if self.task == "segmentation":
            print(f"\n--- Epoch {self.current_epoch} Per-Class Metrics ---")
            for i in range(self.num_classes):
                tp = self.trainer.callback_metrics.get(f"_tp_{i}", 0)
                pred = self.trainer.callback_metrics.get(f"_pred_{i}", 0)
                gt = self.trainer.callback_metrics.get(f"_gt_{i}", 0)
                
                # If both are 0, set Dice and Recall to 1.0 (perfect match with no presence of class)
                if gt == 0 and pred == 0:
                    dice = 1.0  # Perfect match (neither ground truth nor prediction present)
                    recall = 1.0 
                else:
                    dice = 2 * tp / (pred + gt + 1e-8)
                    recall = tp / (gt + 1e-8)
                
                class_name = self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
                print(f"  {class_name}: Dice={dice:.4f}, Recall={recall:.4f}")

        elif self.task == "binary_classification":
            print(f"\n--- Epoch {self.current_epoch} Metrics ---")
            acc = self.trainer.callback_metrics.get("val_acc", 0)
            auc = self.trainer.callback_metrics.get("val_auc", 0)
            f1 = self.trainer.callback_metrics.get("val_f1", 0)
            print(f"  Accuracy: {acc:.4f}, AUC: {auc:.4f}, F1 Score: {f1:.4f}")


        ###########################################################################

    def on_test_epoch_end(self):
        print(f"\n--- Test Per-Class Metrics ---")
        
        # We'll store stats for class 2 specifically to highlight them at the end
        target_class_stats = None

        for i in range(self.num_classes):
            tp = self.trainer.callback_metrics.get(f"_tp_{i}", 0)
            pred = self.trainer.callback_metrics.get(f"_pred_{i}", 0)
            gt = self.trainer.callback_metrics.get(f"_gt_{i}", 0)

            # Metrics Calculation
            if gt == 0 and pred == 0:
                dice = 1.0
                recall = 1.0
                precision = 1.0
            else:
                dice = (2 * tp) / (pred + gt + 1e-8)
                recall = tp / (gt + 1e-8)
                precision = tp / (pred + 1e-8) # TP / (TP + FP)

            class_name = self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
            print(f"  {class_name}: Dice={dice:.4f}, Recall={recall:.4f}, Precision={precision:.4f}")

            # Capture class 2 for the final summary
            if i == 2:
                target_class_stats = (dice, recall, precision)

        # Highlighting the specific target (Class 2)
        if target_class_stats:
            d, r, p = target_class_stats
            print("-" * 30)
            print(f"TARGET (CLASS 2) SUMMARY:")
            print(f"  Precision: {p:.4f}")
            print(f"  Recall:    {r:.4f}")
            print(f"  Dice:      {d:.4f}")
            print("-" * 30)

    # PRedict the mask for every
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        img, mask = batch

        logits = self.forward(img)
        preds = logits.argmax(dim=1)

        return {
            "image": img.detach().cpu(),
            "mask": mask.detach().cpu(),
            "preds": preds.detach().cpu()}
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        return optimizer
    

# MAIN CODE
if __name__ == "__main__":

    #Init code
    SEED = 42
    WANDB_KEY = 'af533223d30eb23340ea3ff6687286eb3dafa6b2'
    num_classes = -1
    BATCH_SIZE = 8
    NUM_WORKERS = 8
    MAX_EPOCHS = 10
    arg_MODEL = "efficientunetpp" #Choose between "unet", "deeplab", "efficientunetpp", or "segformer"
    WANDB = True
    LOSS_FUNC = "dice_ce_loss" #Choose between "cross_entropy", "focal_loss", "dice_loss", or "dice_ce_loss"
    LEARNING_RATE = 5e-4
    JUST_ARTIFACT = False # If True, will set background and tissue to class 0 and all artifacts to class 1 for segmentation task
    arg_mode = "segmentation" #Choose between "segmentation", "binary_classification", or "multilabel_classification"
    FREEZE_ENCODER = False # If True, will freeze the encoder weights during training
    ENCODER_NAME = "timm-efficientnet-b5" # Choose the encoder name for unet and unet++ (e.g. "resnet34", "timm-efficientnet-b5", etc.)
    WEIGHT_DECAY = 1e-4 # L2 regularization strength    
    PREFETCH_FACTOR = 2 # Number of batches to prefetch for DataLoader
    RUN_NAME = f"no_artifact_baseline_{arg_MODEL}_{ENCODER_NAME}_{LOSS_FUNC}"
    DEVICE = [0]

    set_seed(SEED)
    pl.seed_everything(SEED)

    full_database = pd.read_csv("./dataset_train_clean_with_targets.csv", delimiter=',')

    #Split the dataset into training and validation sets (80% training, 20% validation)
    training_df, validation_df = train_test_split(
        full_database,
        test_size=0.2,        # 20% validation
        random_state=SEED,      # ensures reproducibility
        shuffle=True
    )

    print(f"Training samples: {len(training_df)}, Validation samples: {len(validation_df)}")

    # Wandb INITIALIZATION
    wandb_logger = None # Default to None if WANDB is False

    if WANDB:
        print('Activating wandb')
        wandb_key = WANDB_KEY
        wandb.login(key=wandb_key)

        # Let Lightning handle the initialization
        wandb_logger = WandbLogger(
            project="Hopkins pipeline",
            name=f"{RUN_NAME}",
            tags=[arg_MODEL],
            offline = True,
            config={
                "model": arg_MODEL,
                "task": arg_mode,
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "max_epochs": MAX_EPOCHS,
                "lr": LEARNING_RATE,
                "loss_function": LOSS_FUNC,
                "encoder": ENCODER_NAME,
                "just_artifact": JUST_ARTIFACT,
                "freeze_encoder": FREEZE_ENCODER,
            }
        )

    # Segmentation mode
    if arg_mode == "segmentation":

        num_classes = 3
        
        #UNET MODEL
        if arg_MODEL == "unet":
            model = smp.Unet(
                encoder_name=ENCODER_NAME,
                encoder_weights="imagenet",
                classes=num_classes,
                activation=None
            )

        # UNET plus plus
        elif arg_MODEL == "unetpp": 
            model = smp.UnetPlusPlus( encoder_name=ENCODER_NAME, 
                                     encoder_weights="imagenet", 
                                     in_channels=3, 
                                     classes=num_classes, 
                                     activation=None )

        # DeepLabV3+
        elif arg_MODEL == "deeplab":
            model=smp.DeepLabV3Plus(encoder_name = ENCODER_NAME, encoder_weights='imagenet',in_channels=3, classes = num_classes, activation=None)

        # EfficientUnet++
        elif arg_MODEL == "efficientunetpp":
            model = EfficientUnetPlusPlus(encoder_name = ENCODER_NAME, encoder_weights="imagenet", in_channels=3, classes=num_classes)

        elif arg_MODEL == "segformer":
            model = smp.Segformer(encoder_weights='imagenet', in_channels=3, classes=num_classes, activation=None)

        else:
            raise ValueError("Invalid model type. Choose 'unet', 'deeplab', 'efficientunetpp', or 'segformer'.")
    #Classification mode
    else:
        if arg_mode == "binary_classification":
            num_classes = 1 # Binary classification (artifact present or not)
        elif arg_mode == "multilabel_classification":   
            num_classes = 5 # 5 artifact classes
        else:
            raise ValueError("Invalid classification mode. Choose 'binary_classification' or 'multilabel_classification'.")
        
        if arg_MODEL == "efficientnet":
            if ENCODER_NAME == "efficientnet_b5":
                model = models.efficientnet_b5(weights=EfficientNet_B5_Weights.IMAGENET1K_V1)
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes) # 5 artifact classes

            else:
                raise ValueError("Invalid encoder name for efficientnet.")
        
        elif arg_MODEL == "resnet":
            model = models.resnet50(weights="IMAGENET1K_V1")
            model.fc = nn.Linear(model.fc.in_features, num_classes) # 5 artifact classes

        else:
            raise ValueError("Invalid model type for classification.")
        
    data_module = TCGADataModule(
        train_df=training_df,
        val_df=validation_df,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
        just_artifact=JUST_ARTIFACT,
        task=arg_mode
    )

    lit_model = LitSegModel(model=model, 
                            num_classes=num_classes, 
                            lr= LEARNING_RATE, 
                            loss_fn=LOSS_FUNC,
                            weight_decay=WEIGHT_DECAY, 
                            task=arg_mode, 
                            wandb_active=WANDB)

    if WANDB:
        wandb_logger.watch(lit_model.model, log="all", log_freq=10)

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=DEVICE,  # Use GPU 
        max_epochs=MAX_EPOCHS,
        log_every_n_steps= 25,
        logger= wandb_logger if WANDB else None,
        #deterministic=True #Ensures reproducibility
    )

    trainer.fit(lit_model, datamodule=data_module)

    # Save after training
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_type': arg_MODEL,
        'num_classes': num_classes,
        'encoder_name': ENCODER_NAME,  # or whatever you used
    }, f"./saved_models_pipeline/{RUN_NAME}.pth")

    if WANDB:
        wandb.finish()