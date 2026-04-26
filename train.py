import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from torchvision import transforms
from app.model import get_unet_model
from app.dataset import EcommerceDataset 
import os

# 1. Settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 5e-5       # Isse stability bani rahegi
BATCH_SIZE = 2             # CPU ke liye perfect hai
NUM_EPOCHS = 5             # University project ke liye 5 kafi hain

def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    # BatchNorm can break with batch_size=1 (especially when feature map is 1x1).
    # If skipping corrupt samples makes the batch too small, drop the batch.
    if len(batch) < 2:
        return None
    return default_collate(batch)

def train():
    model = get_unet_model().to(DEVICE)
    # Background pixels ko ignore karne ke liye ignore_index use karein
    criterion = nn.CrossEntropyLoss(ignore_index=255) 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = EcommerceDataset(
        image_dir="data/images_compressed",
        mask_dir="data/masks",
        transform=transform
    )
    
    train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=skip_none_collate,
    )

    print(f"Training shuru ho rahi hai on {DEVICE}...")

    # 3. Training Loop
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            if batch is None:
                continue
            data, targets = batch
            data = data.to(DEVICE)
            targets = targets.long().to(DEVICE)

            # Forward pass
            predictions = model(data)['out']
            loss = criterion(predictions, targets)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            
            if batch_idx % 10 == 0:
                # {NUM_EPOCHS:.0f} taaki decimal na dikhe
                print(f"Epoch [{epoch+1}/{NUM_EPOCHS:.0f}] Batch {batch_idx} - Loss: {loss.item():.4f}")

        # Har epoch ke baad model save karein
        torch.save(model.state_dict(), f"models/unet_ecommerce_v{epoch+1}.pth")
        print(f"Epoch {epoch+1} khatam. Model saved!")

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    train()