import cv2
import numpy as np
import os
import glob
from tqdm import tqdm
from PIL import Image  # Standard for RGB handling

# --------------------------
# CONFIGURATION
# --------------------------


# MODE:
# 'TO_COLOR' -> 1-7 integers -> RGB (For Photopea)
# 'TO_CLASS' -> RGB -> 1-7 integers (For Training)
MODE = "TO_CLASS"
# MODE = 'TO_COLOR'

dataset_type = "tcga"  # tcga or interpolai

if MODE == "TO_COLOR":
    INPUT_DIR = "/mnt/l/Inesc-ID/JH backup/datasets/editar/masks"
    OUTPUT_DIR = "/mnt/l/Inesc-ID/JH backup/datasets/editar/to_color"
elif MODE == "TO_CLASS":
    INPUT_DIR = "/mnt/l/Inesc-ID/JH backup/datasets/editar/editadas_prontas"
    OUTPUT_DIR = "/mnt/l/Inesc-ID/JH backup/datasets/editar/to_class"
else:
    raise ValueError("Invalid MODE. Choose 'TO_COLOR' or 'TO_CLASS'.")

if dataset_type == "tcga":
    PALETTE_RGB = np.array(
        [
            [0, 0, 0],  # 0 -> black
            [255, 0, 0],  # 1 -> red
            [0, 255, 0],  # 2 -> green
            [0, 0, 255],  # 3 -> blue
            [255, 255, 0],  # 4 -> yellow
            [255, 0, 255],  # 5 -> magenta
            [0, 255, 255],  # 6 -> cyan
            [255, 128, 0],  # 7 -> orange
            [130, 50, 50],
        ],
        dtype=np.uint8,
    )
else:
    # For JH validation dataset, the palette is as follows:
    PALETTE_RGB = np.array(
        [
            [0, 0, 0],  # 0 error
            [100, 150, 100],  # 1 Islet
            [93, 180, 216],  # 2 Epithelium
            [233, 91, 105],  # 3 Smooth Muscle
            [252, 203, 107],  # 4 Fat
            [149, 125, 173],  # 5 Acinus
            [224, 187, 228],  # 6 ECM
            [255, 255, 255],  # 7 Black, White and Noise
            [247, 145, 106],  # 8 PanIN
            [0, 255, 0],  # 9 Green
        ],
        dtype=np.uint8,
    )

os.makedirs(OUTPUT_DIR, exist_ok=True)
mask_files = glob.glob(os.path.join(INPUT_DIR, "*.png"))

# --------------------------
# EXECUTION
# --------------------------
print(f"Starting conversion in mode: {MODE}")

for fpath in tqdm(mask_files):
    fname = os.path.basename(fpath)
    save_path = os.path.join(OUTPUT_DIR, fname)

    if MODE == "TO_COLOR":
        # 1. Load 1-7 values using OpenCV
        mask = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue

        # 2. Map to RGB colors
        color_mask = PALETTE_RGB[np.clip(mask, 0, 15)]

        # 3. SAVE WITH PILLOW (Always RGB)
        img = Image.fromarray(color_mask.astype(np.uint8))
        img.save(save_path)

    elif MODE == "TO_CLASS":
        # 1. LOAD WITH PILLOW (Ensures RGB order)
        img_pil = Image.open(fpath).convert("RGB")
        img_rgb = np.array(img_pil)

        # 2. Convert back to 0-15 integers
        h, w = img_rgb.shape[:2]
        class_mask = np.zeros((h, w), dtype=np.uint8)

        for i, color in enumerate(PALETTE_RGB):
            match = np.all(img_rgb == color, axis=-1)
            class_mask[match] = i

        # 3. Save single-channel mask with OpenCV
        cv2.imwrite(save_path, class_mask)

print(f"\n✔ Done! Files in {OUTPUT_DIR} are now standard RGB.")
