import torch
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError
import os
import numpy as np

# 1. Setup Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.segmentation.deeplabv3_resnet50(weights='DEFAULT').to(device).eval()

preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

input_dir = 'data/images_compressed'
output_dir = 'data/masks'
os.makedirs(output_dir, exist_ok=True)

print(f"Starting... found {len(os.listdir(input_dir))} images.")

# 2. The Loop with Error Handling
for img_name in os.listdir(input_dir):
    if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(input_dir, img_name)
        
        try:
            input_image = Image.open(img_path).convert("RGB")
            input_tensor = preprocess(input_image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(input_tensor)['out'][0]
            
            output_predictions = output.argmax(0).byte().cpu().numpy()
            mask_img = Image.fromarray(output_predictions * 255).resize(input_image.size)
            mask_img.save(os.path.join(output_dir, img_name.split('.')[0] + ".png"))
            
        except (UnidentifiedImageError, OSError):
            print(f"⚠️ Skipping corrupted image: {img_name}")
            continue

print("✅ Done! Masks generated (corrupted files skipped).")