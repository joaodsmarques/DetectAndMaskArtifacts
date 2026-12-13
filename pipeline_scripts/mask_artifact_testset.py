import torch
import pandas as pd
import matplotlib.pyplot as plt
import os
from PIL import Image
import numpy as np
from torchvision.utils import save_image
from torchvision import models
import lightning as pl
from tqdm import tqdm
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models import segmentation_model_selector, classification_model_selector
from model_training_scripts.artifact_detection import (
    TCGADataModule
)
# ---------------------------
# Denormalization (ImageNet)
# ---------------------------
def denormalize(img):
    mean = torch.tensor([0.485, 0.456, 0.406], device=img.device).view(1,3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=img.device).view(1,3,1,1)
    return img * std + mean


# ---------------------------
# Visualization helper
# ---------------------------
def show_sample(original_img, transformed_img, pred):
    def prep_uint8(x):
        x = x.permute(1, 2, 0).cpu().numpy()
        return x.astype(np.uint8)

    original_img = prep_uint8(original_img)
    transformed_img = prep_uint8(transformed_img)

    plt.figure(figsize=(16, 4))

    plt.subplot(1, 4, 1)
    plt.title("Original Image")
    plt.imshow(original_img)
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Transformed Image (Artifacts White)")
    plt.imshow(transformed_img)
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Predicted Mask")
    plt.imshow(pred, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Overlay")
    plt.imshow(original_img)
    plt.imshow(pred, alpha=0.5, cmap="jet")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

# ---------------------------
# Main pipeline
# ---------------------------
def run_manual_inference(
    detection_model_pth,
    segmentation_model_pth,
    test_csv_path,
    save_path,
    detect_threshold=0.5,
    segment_threshold=0.5
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    NUM_CLASSES = 3
    tile_save_dir = os.path.join(save_path, 'tiles')
    mask_save_dir = os.path.join(save_path, 'masks')
    os.makedirs(tile_save_dir, exist_ok=True)
    os.makedirs(mask_save_dir, exist_ok=True)

    # Load the checkpoint data
    detection_checkpoint = torch.load(detection_model_pth, map_location="cpu")
    segmentation_checkpoint = torch.load(segmentation_model_pth, map_location="cpu")

    print (detection_checkpoint['encoder_name'])
    # Load the models
    detection_model = classification_model_selector(detection_checkpoint['model_type'], 
                                encoder_name = detection_checkpoint['encoder_name'],
                                in_channels = 3, 
                                num_classes = detection_checkpoint['num_classes'])


    
    segmentation_model = segmentation_model_selector(segmentation_checkpoint['model_type'], 
                                encoder_name = segmentation_checkpoint['encoder_name'],
                                in_channels = 3, 
                                num_classes = segmentation_checkpoint['num_classes'])

    #Load the trained weights
    detection_model.load_state_dict(detection_checkpoint['model_state_dict'])
    segmentation_model.load_state_dict(segmentation_checkpoint['model_state_dict'])

    # Prepare for inference
    detection_model.to(device)
    detection_model.eval()

    segmentation_model.to(device)
    segmentation_model.eval()


    test_df = pd.read_csv(test_csv_path)

    data_module = TCGADataModule(
        train_df=test_df,
        val_df=test_df,
        batch_size=1,
        num_workers=8,
        task="segmentation",
        classes = NUM_CLASSES,
        dataset_type = "target",
        get_names=True
    )

    data_module.setup(stage="validate")
    dataloader = data_module.val_dataloader()

    print("\nRunning manual inference...\n")

    limit = 600
    i = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader)):
            
            # Control the number of images to plot
            i += 1
            if i >= limit:
                break

            img, mask, tile_path, mask_path = batch  # img: [1,3,H,W]
            img = img.to(device)
            mask = mask.to(device)

            # ---------------------------
            # Keep normalized image for model
            # ---------------------------
            img_model = img.clone()

            # ---------------------------
            # Convert to visualization space (0–255)
            # ---------------------------
            img_vis = denormalize(img).clamp(0, 1)
            img_vis = (img_vis * 255).byte()

            img_original = img_vis.clone()

            # ---------------------------
            # Detection
            # ---------------------------
            logits_det = detection_model(img_model).squeeze(1)
            is_artifact = (torch.sigmoid(logits_det) > detect_threshold).int().item()

            img_transformed = img_vis.clone()

            # ---------------------------
            # Segmentation
            # ---------------------------
            if is_artifact == 1:

                # Segmentation model predictions
                logits_seg = segmentation_model(img_model)

                # Instead of taking argmax, we will use the raw probabilities to create a soft mask

                probs = torch.softmax(logits_seg, dim=1)
                #artifact_probs = probs[:, 1:6, :, :] # Classes 1-5 are artifacts
                artifact_probs = probs[:, [1, 2, 3, 4, 5], :, :] # Focus on classes 1, 3, 4 which are more easy

                max_artifact_prob, _ = artifact_probs.max(dim=1)

                #Only if the segmentation model is sure of the artifact more than 75%, it will delete it from the original image.
                target_mask = max_artifact_prob > segment_threshold

                img_transformed = img_vis.clone()

                ## Use prediction ONLY to locate artifact regions
                #target_mask = (pred_mask >= 1) & (pred_mask <= 5)

                # Start from ORIGINAL mask
                pred_mask = mask.clone()

                if target_mask.any():
                    mask_exp = target_mask.unsqueeze(1)  # [1,1,H,W]

                    # 1. Paint image
                    img_transformed[mask_exp.expand_as(img_transformed)] = 230

                    # 2. Modify ORIGINAL mask in those regions
                    #pred_mask[target_mask] = 0

            else:
                # Good images: Saved exactly as they are
                # Clone original image and original ground truth mask
                img_transformed = img_vis.clone()
                pred_mask = mask.clone()

            # ---------------------------
            # Move to CPU
            # ---------------------------
            img_original = img_original.cpu()
            img_transformed = img_transformed.cpu()
            pred_mask = pred_mask.cpu()

            # ---------------------------
            # Visualization
            # ---------------------------
            #if is_artifact == 1:
            #    show_sample(
            #        img_original[0],
            #        img_transformed[0],
            #        pred_mask[0]
            #    )
           
           #Saving the dataset
            save_image(
                img_transformed.float() / 255.0,
                os.path.join(tile_save_dir, tile_path[0].split('/')[-1])
            )

            Image.fromarray(
                pred_mask.squeeze(0).byte().cpu().numpy()
            ).save(os.path.join(mask_save_dir, mask_path[0].split('/')[-1]))
            


# ---------------------------
# Main function
# ---------------------------
if __name__ == "__main__":

    # model paths
    detection_model_path = "/media/general_storage6/jsmstorage/artifact_detection/saved_models/detection_models/artifact_efficientnet_efficientnet_b5_BCE_logits.pth"
    segmentation_model_path = "/media/general_storage6/jsmstorage/artifact_detection/saved_models/segmentation_models/artifact_efficientunetpp_timm-efficientnet-b5_dice_ce_loss.pth"
    
    # Dataset csv
    dataset_csv = "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/artifact_with_target/tcga_artifact_with_targets.csv"
    save_masked_dataset_dir = "/media/general_storage6/jsmstorage/artifact_detection/datasets/masked_datasets/artifact_with_targets_masked"

    # Thresholds to difference positive from negative classes from negative to positive
    detect_threshold = 0.5
    segment_threshold = 0.86

    run_manual_inference(
        detection_model_path, 
        segmentation_model_path, 
        dataset_csv, 
        save_masked_dataset_dir, 
        detect_threshold=detect_threshold, 
        segment_threshold = segment_threshold)