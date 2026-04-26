import os
import pickle
import numpy as np
from PIL import Image
from app.feature_extractor import FeatureExtractor

def build_index():
    # Folder banayein agar nahi hai
    if not os.path.exists("models"):
        os.makedirs("models")
        
    fe = FeatureExtractor()
    img_dir = "data/images_compressed"
    features = []
    names = []

    files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Total images found: {len(files)}")
    print("Extracting features (vectors)... Please wait.")
    
    for i, img_name in enumerate(files):
        try:
            img_path = os.path.join(img_dir, img_name)
            img = Image.open(img_path).convert("RGB")
            
            # Har image ka 'fingerprint' banayein
            vector = fe.extract(img)
            features.append(vector)
            names.append(img_name)
            
            if i % 100 == 0:
                print(f"Processed {i}/{len(files)} images...")
        except:
            continue

    # Final Vectors ko save karein
    with open("models/features_index.pkl", "wb") as f:
        pickle.dump({"features": np.array(features), "names": names}, f)
    
    print("✅ Success! features_index.pkl file ban gayi hai.")

if __name__ == "__main__":
    build_index()