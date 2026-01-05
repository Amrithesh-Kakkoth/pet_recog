
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from torchvision import models, transforms
from torchvision.utils import make_grid
from torch.utils.data import DataLoader

from datasets.dataset_arcface import ArcFaceDataset

# config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "data/arcface"
MODEL_PATH = "mobilenet_arcface_backbone.pth"
BATCH_SIZE = 16   # small batch for visualization

# transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# dataset & loader 
dataset = ArcFaceDataset(DATA_ROOT, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# model
backbone = models.mobilenet_v2(weights=None)
backbone.classifier = torch.nn.Identity()

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
backbone.load_state_dict(state_dict)

backbone.to(DEVICE)
backbone.eval()

#use a batch 
images, labels = next(iter(loader))
images = images.to(DEVICE)

#extract embeddings
with torch.no_grad():
    embeddings = backbone(images)
    embeddings = F.normalize(embeddings, dim=1)

# similarity matrix
sim_matrix = embeddings @ embeddings.T
sim_matrix = sim_matrix.cpu().numpy()

# plot similarity matrix
plt.figure(figsize=(6, 6))
plt.imshow(sim_matrix, cmap="viridis")
plt.colorbar()
plt.title("Cosine Similarity Matrix")
plt.xlabel("Image index")
plt.ylabel("Image index")
plt.tight_layout()
plt.show()

#  display images
def unnormalize(img):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    return img * std + mean

imgs = unnormalize(images.cpu())
grid = make_grid(imgs, nrow=4)

plt.figure(figsize=(8, 8))
plt.imshow(grid.permute(1, 2, 0))
plt.axis("off")
plt.title("Images Used for Similarity Matrix")
plt.tight_layout()
plt.show()
