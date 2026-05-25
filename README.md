# ArtifactMaskingInPathology
This repository proposes a pipeline able to train classification (binary and multilabel) and segmentation models for artifact detection in pathology HE images. The goal is to use trained models to mask artifacts in datasets, in order to enable baseline models to ignore them without extra training. 

### Auxiliar_functions
This contains files that help analysing the results and prepare datasets for test and training.
- choose_tiles.py : this script makes you able to compare mask and tiles one above the other and select some for edition;
- color_and_mask_switch.py : from a source folder with masks it transforms those into visual masks (with color) or vice versa
- generate_label__file.py: You give a source path and it creates a csv with mask and tile pairs.

### Training scripts
- artifact_detection.py : by changing the parameters, you can train segmentation models or detection models and save them. This is also used to train a baseline model on the target dataset - a 3 class problem to test our pipeline.
- The notebook contains helping and visualization functions

### Pipeline scripts
This folder contains the files needed to apply the pipeline.
- create_target_dataset.py : Adds targets to the chosen dataset. It only adds the artifacts above tissue. You can change the number of max targets per image and save that dataset;
- test_pipeline.py : Script to run inference in a test set. The goal is tto measure the baseline model performance before and after we apply our pipeline.
- mask_artifact_testset.py - This code applies our pipeline to a dataset chosen by the user, masking the detected artifacts as background and saving this masked dataset, for later testing, into a folder.


# What is missing?
- Apply our pipeline to the interpolAI dataset - check examples with black points;
- Apply our pipeline to the new dataset André sent regarding reconstruction;
- Analysis of our pipeline comparing performance and FLOPs
- Analysis if the detection model is needed in terms of performance and FLOPs - is the detection module really needed?
- Think if we want to extend this pipeline to other modalities (such as CT scan)
- Try to use techniques such as InPainting to better add the artificial targets to the data;
- We can test if our pipeline improves any of the following tasks: cell counting, segmentation of artificial targets, segmentation of specific classes, reconstruction (through segmentation), detection of something (binary classifier to detect something in the images).
- Analisar se, apos aplicar a nossa pipeline, a quantide de classe tissue se mantem intacta -> a nossa pipeline nao destroi demasiado tissue; Verificar isto para várias coisas para ter noção se a pipeline nao apaga informacao importante;
- 
