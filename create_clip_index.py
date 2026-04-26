import os
import pickle
import numpy as np
from PIL import Image
import torch
import clip
from app.clip_extractor import ClipSearchEngine

def build_advanced_index():
    # 1. Folder check karein
    if not os.path.exists("models"):
        os.makedirs("models")
        
    # 2. CLIP Engine load karein
    print("Loading CLIP model... (Isme 1-2 min lag sakte hain)")
    engine = ClipSearchEngine()
    
    img_dir = "data/images_compressed"
    features = []
    names = []

    # 3. Images ki list nikaalein
    files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    total = len(files)
    print(f"Total {total} images ko CLIP ke saath index kiya ja raha hai...")

    # 4. Processing shuru
    for i, img_name in enumerate(files):
        try:
            img_path = os.path.join(img_dir, img_name)
            img = Image.open(img_path).convert("RGB")
            
            # Image ka advanced CLIP vector nikaalein
            vector = engine.get_image_features(img)
            features.append(vector)
            names.append(img_name)
            
            if i % 100 == 0:
                print(f"Progress: {i}/{total} images processed...")
        except Exception as e:
            print(f"Error in {img_name}: {e}")
            continue

    # 5. Final Data Save karein
    with open("models/clip_features_index.pkl", "wb") as f:
        pickle.dump({"features": np.array(features), "names": names}, f)
    
    print("\n✅ Success! clip_features_index.pkl ban gayi hai.")
    print("Ab aapka AI 'Text' aur 'Photo' dono samajh sakta hai!")

if __name__ == "__main__":
    build_advanced_index()