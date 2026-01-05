import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from datasets.dataset_arcface import ArcFaceDataset
from arcface import ArcFaceHead
from torch.utils.data import DataLoader
from torchvision import transforms

# config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
EPOCHS_HEAD = 5
EPOCHS_FINETUNE = 10
NUM_WORKERS = 4
DATA_ROOT = "../data/arcface"
SAVE_PATH = "models/mobilenet_arcface_backbone_new_changed.pth"


#transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness = 0.4,
        contrast = 0.4,
        saturation = 0.4,
        hue =0.1
    ),
    transforms.RandomResizedCrop(224, scale = (0.6, 1.0)),
    transforms.ToTensor(),
    transforms.RandomErasing(
        p=0.3,
        scale = (0.02,0.2),
        ratio = (0.3,3.33)
    ),
    transforms.Normalize(
        mean = [0.485,0.456,0.406],
        std = [0.229, 0.224, 0.225]
    )
])
#dataset
dataset = ArcFaceDataset(DATA_ROOT, transform = transform)
num_classes = len(dataset.identity_map)


loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    drop_last=True
)


"""loader_stage_a = DataLoader(
    dataset,
    batch_size = BATCH_SIZE_A,
    shuffle = True,
    num_workers = NUM_WORKERS,
    drop_last = True
)

loader_stage_b = DataLoader(
    dataset,
    batch_size = BATCH_SIZE_B,
    shuffle = True,
    num_workers = NUM_WORKERS,
    drop_last = True
)"""
# model
backbone = models.mobilenet_v2(weights = models.MobileNet_V2_Weights.DEFAULT)
backbone.classifier = nn.Identity()
backbone.to(DEVICE)

arcface = ArcFaceHead(
    in_features = 1280,
    num_classes = num_classes,
    s=30.0,
    m=0.5
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

# Stage A - Head only
for p in backbone.parameters():
    p.requires_grad = False

optimizer = optim.Adam(arcface.parameters(), lr = 1e-3)

print("\n[Stage A] Training for head only (ArcFace)")
for epoch in range(EPOCHS_HEAD):
    arcface.train()
    total_loss= 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        with torch.no_grad():
            embeddings = backbone(images)
        logits = arcface(embeddings, labels)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        print(f"EPOCH [{epoch+1}/{EPOCHS_HEAD}] Loss: {total_loss/len(loader):.4f}")




# Stage B : Fine tuning
for p in backbone.parameters():
    p.requires_grad = True

optimizer = optim.Adam([
    {"params":backbone.parameters(), "lr":1e-5},
    {"params":arcface.parameters(), "lr":1e-4}
])

print("\n[Stage B]  Fine tuning backbone + ArcFacehead")

for epoch in range(EPOCHS_FINETUNE):
    backbone.train()
    arcface.train()
    total_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        embeddings = backbone(images)
        logits = arcface(embeddings, labels)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/{EPOCHS_FINETUNE}] Loss: {total_loss/len(loader):.4f}")


# save backbone
torch.save(backbone.state_dict(), SAVE_PATH)
print(f"\nBackbone saved -> {SAVE_PATH}")


