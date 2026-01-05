import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torch.utils.data import random_split, DataLoader
from dataset_test import train_dataset

# config 
batch_size = 8
epochs = 15
lr = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# train_test ans validation
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size

train_ds, val_ds = random_split(train_dataset,[train_size, val_size])

train_loader = DataLoader(
    train_ds,
    batch_size = batch_size,
    shuffle = True,
    num_workers = 2
)

val_loader = DataLoader(
    val_ds,
    batch_size = batch_size,
    shuffle = False,
    num_workers = 2
)

# model
model = models.mobilenet_v2(
    weights = models.MobileNet_V2_Weights.DEFAULT
)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    2
)

model = model.to(device)

# loss and optimizer
criterion = nn.CrossEntropyLoss()


#    Training loop
for p in model.features.parameters():
    p.requires_grad = True

#optimizer
optimizer = torch.optim.Adam(
    [
        {"params": model.features.parameters(), "lr":1e-5},
        {"params": model.classifier.parameters(), "lr":1e-3}
     ]
)

for epoch in range(epochs):
    model.train()
    running_loss = 0

    for images, lables in train_loader:
        images = images.to(device)
        lables = lables.to(device)

        optimizer.zero_grad
        outputs = model(images)
        loss = criterion(outputs, lables)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    
    # validation
    
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, lables in val_loader:
            images = images.to(device)
            lables = lables.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim = 1)
            correct += (preds == lables).sum().item()
            total += lables.size(0)

    acc = correct / total

    print(f"Epoch [{epoch+1}/{epochs}]"
        f"Loss: {avg_loss:.4f}"
        f"Val Acc: {acc:.4f}"
          )

# to save the model
torch.save(model.state_dict(),"mobilenet_pet_classifier.pth")
print("Model saved.")
