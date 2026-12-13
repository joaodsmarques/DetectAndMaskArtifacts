import os
import re
import csv
import sys

# ---- CONFIGURE HERE ----
ROOT = "/media/general_storage6/jsmstorage/artifact_detection/datasets/masked_datasets/artifact_with_targets_masked"  # main folder
OUTPUT_CSV = "./tcga_masked_artifact_with_targets.csv"    # nome do csv final
file_format = "tcga_format" # FLAG to let the sript know how to process the file names.
# -------------------------

rows = []

masks_dir = os.path.join(ROOT, "masks")
tiles_dir = os.path.join(ROOT, "tiles")

if not os.path.isdir(masks_dir) or not os.path.isdir(tiles_dir):
    raise Exception("Invalid path for dataset or dataset does not exist.")
    

# Process all masks
for mask_file in os.listdir(masks_dir):
    if not mask_file.endswith(".png"):
        continue
    
    #Get the tile name based on the mask name format
    if file_format == "jh_filtered":
        tile_file = mask_file.replace("_mask.png", ".png")

    elif file_format == "tcga_format":
        tile_file = mask_file.split("_")[0] + "_" + mask_file.split("_mask")[1]

    else:
        raise Exception("Data name format not implemented!")
    

    tile_path = os.path.join(tiles_dir, tile_file)
    mask_path = os.path.join(masks_dir, mask_file)

    if not os.path.exists(tile_path):
        print(f"Tile {tile_file} not found.")
        continue

    # Save row
    rows.append([mask_path, tile_path])

# Write CSV
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["mask_path", "tile_path"])
    writer.writerows(rows)

