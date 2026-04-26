import torch
import torch.nn as nn
from torchvision import models, transforms

class FeatureExtractor:
    def __init__(self):
        # We use ResNet50 to turn images into mathematical fingerprints
        self.model = models.resnet50(weights='DEFAULT')
        # We remove the last layer because we want features, not a classification
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract(self, img_pil):
        img_tensor = self.transform(img_pil).unsqueeze(0)
        with torch.no_grad():
            feature = self.model(img_tensor)
        # Flatten the output into a single list of numbers
        return feature.flatten().numpy()

print("Feature Extractor ready for Phase 4!")