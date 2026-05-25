'''
The goal of this script is to run the base model on the artifact test set vs the masked artifact test set
'''

import torch
import pandas as pd
import lightning as pl
from lightning.pytorch.callbacks import TQDMProgressBar
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models import segmentation_model_selector, classification_model_selector
from model_training_scripts.artifact_detection import (
    TCGADataModule, 
    LitSegModel, 
)

def run_lightning_test(checkpoint_path, test_csv_path):
    
    # Load the checkpoint data
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_type = checkpoint['model_type']
    num_classes = checkpoint['num_classes']
    encoder_name = checkpoint['encoder_name']

    # Rebuild the Raw Model
    model = segmentation_model_selector(
        arg_model = model_type,
        encoder_name = encoder_name,
        encoder_weights = None,
        num_classes = num_classes
    )

    # LitSegModel and Load State Dict
    # Note: We pass dummy values for lr/loss because we are only testing
    lit_model = LitSegModel(model=model, num_classes=num_classes, loss_fn="dice_ce_loss", task="segmentation")
    lit_model.model.load_state_dict(checkpoint['model_state_dict'])

    # Prepare DataModule
    test_df = pd.read_csv(test_csv_path)
    # We use test_df for both train/val arguments to satisfy the DataModule, 
    # but we will only call the val_dataloader
    data_module = TCGADataModule(
        train_df=test_df, 
        val_df=test_df, 
        batch_size=8,  
        num_workers=8,
        dataset_type = "target",
        classes = 3,
        task="segmentation"
    )

    # 5. Initialize Trainer and Run Test
    # We use trainer.validate or trainer.test (if you implement test_step)
    # Since your script has validation_step, let's use trainer.validate
    trainer = pl.Trainer(
        accelerator="gpu", 
        devices=[0], 
        callbacks=[TQDMProgressBar(refresh_rate=20)]
        )
    
    print("\nStarting Lightning Validation Routine...")
    trainer.test(model=lit_model, datamodule=data_module)

if __name__ == "__main__":

    #Select base model that does not see artifacts and the masked dataset
    base_model = "/media/general_storage6/jsmstorage/artifact_detection/saved_models/baseline_target_models/segmentation_target_deeplab_resnet50_dice_ce_loss.pth"
    dataset_csv = "/media/general_storage6/jsmstorage/artifact_detection/datasets/masked_datasets/artifact_with_targets_masked/tcga_masked_artifact_with_targets.csv"
    #CSV = "/media/general_storage6/jsmstorage/artifact_detection_code/dataset_csvs/artifact_with_target.csv" 
    run_lightning_test(base_model, dataset_csv)