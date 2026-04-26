import torch
import clip
from PIL import Image

class ClipSearchEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # ViT-B/32 ek balance model hai (fast aur accurate)
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)

    def get_image_features(self, image):
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(image_input)
        return features.cpu().numpy().flatten()

    def get_text_features(self, text):
        text_input = clip.tokenize([text]).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(text_input)
        return features.cpu().numpy().flatten()