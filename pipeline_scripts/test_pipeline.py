import torch
import pandas as pd
import lightning as pl
from lightning.pytorch.callbacks import TQDMProgressBar
from artifact_detection_pipeline import (
    TCGADataModule, 
    LitSegModel, 
    EfficientUnetPlusPlus
)
import segmentation_models_pytorch as smp

def run_lightning_test(checkpoint_path, test_csv_path):
    # 1. Load the checkpoint data
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_type = checkpoint['model_type']
    num_classes = checkpoint['num_classes']
    encoder_name = checkpoint['encoder_name']

    # 2. Rebuild the Raw Model
    if model_type == "deeplab":
        model = smp.DeepLabV3Plus(encoder_name=encoder_name, encoder_weights=None, classes=num_classes)
    elif model_type == "efficientunetpp":
        model = EfficientUnetPlusPlus(encoder_name=encoder_name, classes=num_classes)
    # Add other architectures if needed...

    # 3. Wrap in LitSegModel and Load State Dict
    # Note: We pass dummy values for lr/loss because we are only testing
    lit_model = LitSegModel(model=model, num_classes=num_classes, loss_fn="dice_ce_loss", task="segmentation")
    lit_model.model.load_state_dict(checkpoint['model_state_dict'])

    # 4. Prepare DataModule
    test_df = pd.read_csv(test_csv_path)
    # We use test_df for both train/val arguments to satisfy the DataModule, 
    # but we will only call the val_dataloader
    data_module = TCGADataModule(
        train_df=test_df, 
        val_df=test_df, 
        batch_size=8,  
        num_workers=8,
        task="segmentation"
    )

    # 5. Initialize Trainer and Run Test
    # We use trainer.validate or trainer.test (if you implement test_step)
    # Since your script has validation_step, let's use trainer.validate
    trainer = pl.Trainer(accelerator="gpu", devices=[0], callbacks=[TQDMProgressBar(refresh_rate=20)])
    
    print("\nStarting Lightning Validation Routine...")
    trainer.test(model=lit_model, datamodule=data_module)

if __name__ == "__main__":

    #Select base model that does not see artifacts and the masked dataset
    CKPT = "/media/general_storage6/jsmstorage/artifact_detection_code/saved_models_pipeline/no_artifact_baseline_deeplab_resnet50_dice_ce_loss.pth"
    CSV = "/media/general_storage6/jsmstorage/artifact_detection_code/dataset_csvs/new_pipeline_testset.csv"
    #CSV = "/media/general_storage6/jsmstorage/artifact_detection_code/dataset_csvs/artifact_with_target.csv" 
    run_lightning_test(CKPT, CSV)