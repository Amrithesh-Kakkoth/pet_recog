import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision import models
from dataset_test import train_loader

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#  load model like the previous one
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    2
)

state_dict = torch.load(
    "mobilenet_pet_classifier.pth",
    map_location = device,
    weights_only = True
)
model.load_state_dict(state_dict)

# remove classifier
model.classifier = nn.Identity()
model = model.to(device)
model.eval()


#  Get a Batch
images, labels = next(iter(train_loader))
images = images.to(device)

# extract embeddings
with torch.no_grad():
    embeddings = model(images)
    embeddings = F.normalize(embeddings, dim = 1)

# sim[i, j] = similarity between image i and j
sim = embeddings @ embeddings.T #[B, B]

print("similarity matrix:\n", sim, flush = True)

