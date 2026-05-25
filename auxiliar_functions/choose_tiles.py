import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import cv2
import re

# --------------------------
# CONFIGURATION
# --------------------------

TILE_DIR = "./TILE_DIR"
MASK_DIR = "./MASK_DIR"

DISPLAY_OR_SAVE = "save"

'''
mode = "tcga_name_format" - name format adapted to tcga data (our training dataset)
mode = "jh_name_format" - name format adapted to jh data (interpolai_testset)
'''
mode = "tcga_name_format"

# This defines if you want to see more of the mask or more of the real image
ALPHA = 0.4 

PALETTE_RGB = np.array([
    [0,   0,   0],    # 0 -> black
    [255, 0,   0],    # 1 -> red
    [0,   255, 0],    # 2 -> green
    [0,   0,   255],  # 3 -> blue
    [255, 255, 0],    # 4 -> yellow
    [255, 0,   255],  # 5 -> magenta
    [0,   255, 255],  # 6 -> cyan
    [255, 128, 0],    # 7 -> orange
], dtype=np.uint8)

# Helper function for Natural Sorting (1, 2, 10 instead of 1, 10, 2)
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

# Get and sort tile paths
tile_paths = glob.glob(os.path.join(TILE_DIR, "*.png"))
tile_paths.sort(key=natural_sort_key)

print(f"Found {len(tile_paths)} tiles. Sorted by number.")

plt.close('all')
plt.ion()

# Create figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

start = input("Choose the index of the tile you want to start:")
missing_masks = []
i = 0
for t_path in tile_paths:

    #In order start from a specific tile index 
    if i < int(start):
        i+=1
        continue
    
    fname = os.path.basename(t_path)

    if mode == "tcga_name_format":
        prefix, suffix = fname.rsplit('_', 1)
        mask_fname = f"{prefix}_mask{suffix}"
        m_path = os.path.join(MASK_DIR, mask_fname)

    elif mode == "jh_name_format":
        m_path = os.path.join(MASK_DIR, fname.split('.')[0] + '_mask.png')
        mask_fname = m_path.split("/")[-1]

    else:
        raise ValueError("Invalid mode. Choose 'tcga_name_format' or 'jh_name_format'.")
    
    if not os.path.exists(m_path):
        print(m_path)

        if not os.path.exists(m_path):
            missing_masks.append(m_path)
            continue

    # Load and process
    img_bgr = cv2.imread(t_path)
    if img_bgr is None: continue
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(m_path, cv2.IMREAD_UNCHANGED)
    if mask is None: continue
    if len(mask.shape) == 3: mask = mask[:, :, 0]

    # Map mask to colors
    mask_clipped = np.clip(mask, 0, len(PALETTE_RGB) - 1)
    mask_rgb = PALETTE_RGB[mask_clipped]

    # Create Blend
    blended = cv2.addWeighted(img_rgb, 1 - ALPHA, mask_rgb, ALPHA, 0)

    # Update 3-Panel Display
    axes[0].clear()
    axes[0].imshow(img_rgb)
    axes[0].set_title("Raw Tile (H&E)")
    
    axes[1].clear()
    axes[1].imshow(mask_rgb)
    axes[1].set_title("Categorical Mask")
    
    axes[2].clear()
    axes[2].imshow(blended)
    axes[2].set_title("Overlay Blend")

    for ax in axes:
        ax.axis('off')

    fig.suptitle(f"Reviewing tile {i}: {fname}", fontsize=14)
    
    if DISPLAY_OR_SAVE == "display":
        plt.draw()
        plt.pause(0.2) 

        # Terminal Input
        user_choice = input(f"Action for {fname} (d=delete, e = edit, q=quit, Enter=keep): ").lower().strip()

        if user_choice == 'q':
            break
        elif user_choice == 'd':
            print(f"Removing {fname} and {mask_fname}...")
            os.remove(t_path)
            os.remove(m_path)

        elif user_choice == 'e':
            if not fname.startswith("Edit_"):
                new_tile_name = "Edit_" + fname
                new_mask_name = "Edit_" + mask_fname
                
                new_t_path = os.path.join(TILE_DIR, new_tile_name)
                new_m_path = os.path.join(MASK_DIR, new_mask_name)
                
                os.rename(t_path, new_t_path)
                os.rename(m_path, new_m_path)
                print(f"Renamed to: {new_tile_name}")
            else:
                print(f"File {fname} is already marked for edit.")

        else:
            print("Kept.")

    elif DISPLAY_OR_SAVE == "save":
        preview_path = f"./MASK_OVER_TILES/{str(i)}_example_preview.png"
        fig.savefig(preview_path, dpi=120, bbox_inches="tight")
        print(f"Preview saved to: {preview_path}")

    else:
        raise ValueError("DISPLAY_OR_SAVE choice not yet implemented.")

    #Index counter
    i+=1

print(missing_masks)
plt.ioff()
plt.close('all')
print("QC Session Finished.")