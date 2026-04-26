import os
from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset
import numpy as np

class EcommerceDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        # Mask filename handle karein (.jpg ko .png se replace karke)
        mask_name = os.path.splitext(self.images[index])[0] + ".png"
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        try:
            # 1. Image load aur resize karein
            image = Image.open(img_path).convert("RGB")
            image = image.resize((256, 256), Image.BILINEAR)

            # 2. Mask load aur resize karein (Size mismatch fix yahan hai)
            mask = Image.open(mask_path).convert("L")
            mask = mask.resize((256, 256), Image.NEAREST)
        except (FileNotFoundError, UnidentifiedImageError, OSError):
            # Bad/corrupt image or missing mask -> skip sample
            return None
        
        mask = np.array(mask, dtype=np.float32)
        mask[mask > 0] = 1.0 # Background 0, Product 1

        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(mask, dtype=torch.long)