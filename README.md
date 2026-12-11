# ArtifactMaskingInPathology
This repository proposes a pipeline to train classification (binary and multilabel) and segmentation models for artifact detection in pathology H&E images. The goal is to use the trained models to mask artifacts in datasets, so that baseline models can to ignore them without extra training. 

> **Paper:** submitted to MIDL 2027.

### Auxiliar_functions
This contains files that help analysing the results and prepare datasets for test and training.
- `choose_tiles.py` : this script makes you able to compare mask and tiles one above the other and select some for edition;
- `color_and_mask_switch.py` : from a source folder with masks it transforms those into visual masks (with color) or vice versa
- `generate_label_file.py`: You give a source path and it creates a csv with mask and tile pairs.


### Auxiliar_scripts
- `lizard_make_patches.py`: splits the Lizard images, nuclei labels and overlays into 512 × 512 patches (images smaller than 512 px are upscaled first), rebuilding the labels for each patch and writing an `info.csv`;
- `lizard_add_artifacts.py`: adds realistic synthetic artifacts (fold, pen marker, blur, air bubble, dark spot) to a chosen fraction of the Lizard patches, balanced across artifact types and source datasets. Patches that already contain a real artifact are kept unchanged. It saves the images, the unchanged nuclei labels, an artifact mask per patch and an updated `info.csv`;
- `HoverNext_Inference/main_glas.py`: runs [HoVer-NeXt](https://github.com/digitalpathologybern/hover_next_inference) nuclei detection on the GlaS tiles of Lizard, to study whether our pipeline improves a downstream quantitative measure (nuclear density) that depends on segmentation quality.


### Training scripts
- `artifact_detection.py` : by changing the parameters, you can train segmentation models or detection models and save them. This is also used to train a baseline model on the target dataset - a 3 class problem to test our pipeline.
- `artifact_detection_fm.py`: same as `artifact_detection.py` (same data, splits, metrics and command line), but with the pathology foundation models UNI2-h or Virchow2 as the backbone, so the results of both scripts can be compared directly.
- The notebook contains helping and visualization functions


### Pipeline scripts
This folder contains the files needed to apply the pipeline.
- `test_pipeline.py` : Script to run inference in a test set. The goal is to measure the baseline model performance before and after we apply our pipeline;
- `mask_artifact_testset.py` - This code applies our pipeline to a dataset chosen by the user, masking the detected artifacts as background and saving this masked dataset, for later testing, into a folder.

