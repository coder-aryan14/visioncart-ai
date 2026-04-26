import torch
import torch.nn as nn
from torchvision import models

def get_unet_model():
    # We use a pre-trained ResNet as the backbone (the left side of the U)
    # This makes your project "Smart" because it already knows what objects look like
    base_model = models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
    base_model.eval() # Set to evaluation mode
    return base_model

print("U-Net logic loaded successfully!")