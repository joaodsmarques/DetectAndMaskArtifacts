import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
import random
import albumentations as A
from tqdm import tqdm

# -------------------------------------------------
# Mask remapping
# -------------------------------------------------

def remap_mask(mask):
    """
    Keep class 1 (tissue).
    Remap class 7 (background) to 0.
    All other classes are set to 0.
    So mask classes become 0, 1 and 2 (Background, Tissue and Target)
    """
    mask_remap = np.zeros_like(mask)
    mask_remap[mask == 1] = 1 
    mask_remap[mask == 7] = 0 # Explicitly set, though zeros_like handles it
    return mask_remap


# -------------------------------------------------
# Load target
# -------------------------------------------------

def load_random_target(target_pairs):
    img_path, mask_path = random.choice(target_pairs)
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None or mask is None:
        raise FileNotFoundError(f"Could not load image or mask: {img_path}")
        
    return img, mask


# -------------------------------------------------
# Main augmentation pipeline
# -------------------------------------------------
def add_targets(tile_path, mask_path, target_pairs, min_targets = 0, max_targets = 5, scale = [-0.95, -0.85]):
    tile_img = cv2.imread(tile_path)
    tile_mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # Apply remapping to the base tile mask
    tile_mask = remap_mask(tile_mask_raw)

    n_targets = random.randint(min_targets, max_targets) # It will add from 0 to 
    tile_h, tile_w = tile_img.shape[:2]

    transform_target = A.Compose([
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=20, val_shift_limit=20, p=0.8),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.RGBShift(r_shift_limit=15, g_shift_limit=10, b_shift_limit=15, p=0.5),
        A.ShiftScaleRotate(shift_limit=0, scale_limit=(scale[0], scale[1]), rotate_limit=360, p=1),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
    ])

    quit_now = False
    for i in range(n_targets):
        t_img_raw, t_mask_raw = load_random_target(target_pairs)

        augmented = transform_target(image=t_img_raw, mask=t_mask_raw)
        t_img_aug = augmented["image"]
        t_mask_aug = augmented["mask"]
        
        th, tw = t_img_aug.shape[:2]

        y1 = random.randint(-th // 2, tile_h - th // 2)
        x1 = random.randint(-tw // 2, tile_w - tw // 2)
        y2, x2 = y1 + th, x1 + tw

        tile_y1, tile_y2 = max(0, y1), min(tile_h, y2)
        tile_x1, tile_x2 = max(0, x1), min(tile_w, x2)

        t_y1, t_y2 = max(0, -y1), min(th, tile_h - y1)
        t_x1, t_x2 = max(0, -x1), min(tw, tile_w - x1)

        if tile_y2 <= tile_y1 or tile_x2 <= tile_x1:
            continue

        img_slice = tile_img[tile_y1:tile_y2, tile_x1:tile_x2]
        mask_slice = tile_mask[tile_y1:tile_y2, tile_x1:tile_x2]
        
        t_img_crop = t_img_aug[t_y1:t_y2, t_x1:t_x2]
        t_mask_crop = t_mask_aug[t_y1:t_y2, t_x1:t_x2]

        # 1. Create binary mask of the target. 
        # (Assuming target pixels in source are > 0. Adjust if targets have a specific ID)
        target_mask_binary = (t_mask_crop > 0).astype(np.uint8)

        ##############################
        # Prevents the target from being over old artifacts
        ##############################
        # Check whether target would be placed only on normal tissue
        valid_tissue = (mask_slice == 1)
        target_pixels = target_mask_binary > 0

        if target_pixels.sum() == 0:
            continue

        if not np.all(valid_tissue[target_pixels]):
            continue
        
        # 2. ERODE: Removes edge artifacts
        kernel = np.ones((3, 3), np.uint8)
        eroded_mask = cv2.erode(target_mask_binary, kernel, iterations=1)

        # 3. FEATHER
        soft_mask = cv2.GaussianBlur(eroded_mask.astype(np.float32), (7, 7), 0)
        soft_mask = np.expand_dims(soft_mask, axis=-1) 

        # 4. BLEND
        img_slice_f = img_slice.astype(np.float32)
        t_img_crop_f = t_img_crop.astype(np.float32)
        
        blended = (t_img_crop_f * soft_mask) + (img_slice_f * (1.0 - soft_mask))
        tile_img[tile_y1:tile_y2, tile_x1:tile_x2] = blended.astype(np.uint8)

        # We use the eroded mask to label the new target as class 2
        mask_slice[eroded_mask > 0] = 2 
        tile_mask[tile_y1:tile_y2, tile_x1:tile_x2] = mask_slice

        # Apply cv2 inpainting
        target_region = eroded_mask.astype(np.uint8)

        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(target_region, kernel, iterations=1)

        # Ring around the target only
        seam_mask = ((dilated > 0) & (target_region == 0)).astype(np.uint8) * 255

        full_seam_mask = np.zeros(tile_mask.shape, dtype=np.uint8)
        full_seam_mask[tile_y1:tile_y2, tile_x1:tile_x2] = seam_mask

        tile_img = cv2.inpaint(
            tile_img,
            full_seam_mask,
            inpaintRadius=3,
            flags=cv2.INPAINT_TELEA
        )
    
    # Optional: uncomment to debug visually during loop
    # quit_now = show_step(tile_img, tile_mask, "Blending Result")

    return tile_img, tile_mask, quit_now

def get_target_pairs(targets_folder):

    imgs = sorted([
        f for f in os.listdir(targets_folder)
        if f.endswith(".png") and "_mask" not in f
    ])

    pairs = []

    for img in imgs:

        mask = img.replace(".png", "_mask.png")

        img_path = os.path.join(targets_folder, img)
        mask_path = os.path.join(targets_folder, mask)

        if os.path.exists(mask_path):
            pairs.append((img_path, mask_path))

    return pairs

def get_target_pairs(targets_folder):

    imgs = sorted([
        f for f in os.listdir(targets_folder)
        if f.endswith(".png") and "_mask" not in f
    ])

    pairs = []

    for img in imgs:

        mask = img.replace(".png", "_mask.png")

        img_path = os.path.join(targets_folder, img)
        mask_path = os.path.join(targets_folder, mask)

        if os.path.exists(mask_path):
            pairs.append((img_path, mask_path))

    return pairs

# -------------------------------------------------
# Define folders here 
# -------------------------------------------------

DATA_TYPE = "artifact"
MIN_TARGETS = 1
MAX_TARGETS = 10

targets_folder = "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/targets"

if DATA_TYPE == "clean":
    base_folder = "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/clean_no_target"
    output_folder = "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/clean_with_target"

elif DATA_TYPE == "artifact":
    base_folder = "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/artifact_no_target"
    output_folder = "/media/general_storage6/jsmstorage/artifact_detection/datasets/target_datasets/artifact_with_target"

else:
    raise ValueError("Invalid DATA_TYPE. Choose 'clean' or 'artifact'.")

#------------------------------------------------------------------------------------

tiles_folder = os.path.join(base_folder, "tiles")
masks_folder = os.path.join(base_folder, "masks")

output_tiles = os.path.join(output_folder, "tiles")
output_masks = os.path.join(output_folder, "masks")

os.makedirs(output_tiles, exist_ok=True)
os.makedirs(output_masks, exist_ok=True)


target_pairs = get_target_pairs(targets_folder)

tile_files = sorted(os.listdir(tiles_folder))
quit = False

for tile_file in tqdm(tile_files):

    tile_path = os.path.join(tiles_folder, tile_file)

    mask_file = tile_file.split('_')[0] + "_mask" + tile_file.split('_')[1]
    mask_path = os.path.join(masks_folder, mask_file)

    if not os.path.exists(mask_path):
        print("Mask not found:", mask_file)
        continue

    print("Processing:", tile_file)

    img, mask, quit = add_targets(tile_path, mask_path, target_pairs, min_targets = MIN_TARGETS, max_targets=MAX_TARGETS)

    cv2.imwrite(os.path.join(output_tiles, tile_file), img)
    cv2.imwrite(os.path.join(output_masks, mask_file), mask)