import torch
import torch.nn as nn
from torchvision import models
from datasets.dataset_test import train_loader

# checking device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load mobile-net-v2
model =  models.mobilenet_v2(
    weights = models.MobileNet_V2_Weights.DEFAULT
)

# replace classifier for 2 classes

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    2
)

model = model.to(device)
model.eval()

# forward pass sanity checks
images, lables = next(iter(train_loader))
images = images.to(device)

with torch.no_grad():
    outputs = model(images)

print("Output shape: ", outputs.shape)
