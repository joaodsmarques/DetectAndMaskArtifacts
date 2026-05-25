import segmentation_models_pytorch as smp
from .efficientunetplusplus import EfficientUnetPlusPlus
from torchvision import models
from torchvision.models import EfficientNet_B4_Weights, EfficientNet_B5_Weights
import torch.nn as nn

def segmentation_model_selector(arg_model, 
                                encoder_name, 
                                encoder_weights = "imagenet", 
                                in_channels = 3, 
                                num_classes = 7):
    
    arg_model = arg_model.lower()

    if arg_model == "unet":
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels = in_channels,
            classes=num_classes,
            activation=None,
        )

    elif arg_model == "unetpp":

        return smp.UnetPlusPlus (
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels = in_channels,
            classes=num_classes,
            activation=None 
        )

    elif arg_model == "deeplab":
        return smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
        )

    elif arg_model == "efficientunetpp":
        return EfficientUnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
        )

    elif arg_model == "segformer":
        return smp.Segformer(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
        )

    else:
        raise ValueError(
            "Invalid model type. Choose 'unet', 'unetpp', 'deeplab', 'efficientunetpp', or 'segformer'."
        )
    

def classification_model_selector(arg_model, 
                                encoder_name = "efficientnet-b5",
                                encoder_weights = None,
                                in_channels = 3, 
                                num_classes = 1):
    
    arg_model = arg_model.lower()

    if arg_model == "efficientnet":
            
            if encoder_name == "efficientnet-b4":
                model = models.efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1)
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
                return model
            
            elif encoder_name == "efficientnet-b5" or encoder_name == "timm-efficientnet-b5" or encoder_name == "efficientnet_b5":
                model = models.efficientnet_b5(weights=EfficientNet_B5_Weights.IMAGENET1K_V1)
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
                return model

            else:
                raise ValueError("Invalid or not implemented encoder name for efficientnet.")
        
    elif arg_model == "resnet":
        
        if encoder_name == "resnet18":
            model = models.resnet18(weights="IMAGENET1K_V1")
            model.fc = nn.Linear(model.fc.in_features, num_classes) 
            return model
        
        elif encoder_name == "resnet34":
            model = models.resnet34(weights="IMAGENET1K_V1")
            model.fc = nn.Linear(model.fc.in_features, num_classes) 
            return model
        
        if encoder_name == "resnet50":
            model = models.resnet50(weights="IMAGENET1K_V1")
            model.fc = nn.Linear(model.fc.in_features, num_classes) 
            return model

        elif encoder_name == "resnet101":
            model = models.resnet101(weights="IMAGENET1K_V1")
            model.fc = nn.Linear(model.fc.in_features, num_classes) 
            return model
        else:
            raise ValueError("Invalid or not implemented encoder name for resnet.")

    else:
        raise ValueError(
            "Invalid model type. Choose 'efficientnet' or 'resnet'.")
