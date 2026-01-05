import torch 
import torch.nn as nn
from torchvision import models
from datasets.dataset_test import train_loader

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 
model = models.mobilenet_v2(weights= None)

#recreate the initial 2 class classifier
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    2
)

#state loader

state_dict = torch.load("mobilenet_pet_classifier.pth", map_location= device, weights_only = True)

model.load_state_dict(state_dict)

# remove classifier head
# mobilenet_v2: features -> pooling -> classifier
# we keep features + pooling and we drop the classifier
model.classifier = nn.Identity()

model = model.to(device)
model.eval()

# one batch
images, lables = next(iter(train_loader))
images = images.to(device)

# forward pass
with torch.no_grad():
    embeddings = model(images)

print("embeddings shape:", embeddings.shape)

