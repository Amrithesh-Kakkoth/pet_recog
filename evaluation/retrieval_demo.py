import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

from datasets.dataset_arcface import ArcFaceDataset

# ------------------ config ------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "../data/arcface"
MODEL_PATH = "models/mobilenet_arcface_backbone_new_changed.pth"
TOP_K = 5
THRESHOLD = 0.65

# ------------------ transforms ------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------ load backbone ------------------
backbone = models.mobilenet_v2(weights=None)
backbone.classifier = nn.Identity()
backbone.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only = True))
backbone = backbone.to(DEVICE).eval()

# ------------------ dataset ------------------
dataset = ArcFaceDataset(DATA_ROOT, transform=transform)

# ------------------ build gallery ------------------
gallery_embeddings = []
gallery_paths = []

with torch.no_grad():
    for i in range(len(dataset)):
        img, _ = dataset[i]
        img = img.unsqueeze(0).to(DEVICE)

        emb = backbone(img)
        emb = F.normalize(emb, dim=1)

        gallery_embeddings.append(emb.cpu())
        gallery_paths.append(dataset.samples[i][0])

gallery_embeddings = torch.cat(gallery_embeddings, dim=0)

# ------------------ query (dataset index OR custom image) ------------------
QUERY_INDEX = 0  # change this to test different pets

query_img_pil = Image.open("pipi.jpg").convert("RGB")
query_img = transform(query_img_pil).unsqueeze(0).to(DEVICE)
#query_path = gallery_paths[QUERY_INDEX]
#query_img_pil = Image.open(query_path).convert("RGB")
#query_img = transform(query_img_pil).unsqueeze(0).to(DEVICE)

# ------------------ extract query embedding ------------------
with torch.no_grad():
    query_emb = backbone(query_img)
    query_emb = F.normalize(query_emb, dim=1)

# ------------------ similarity ------------------
sims = torch.matmul(query_emb.cpu(), gallery_embeddings.T).squeeze(0)
topk_vals, topk_idx = torch.topk(sims, TOP_K)

# ------------------ print results ------------------
print("\n🔎 Retrieval results:")
for rank, (score, idx) in enumerate(zip(topk_vals, topk_idx), start=1):
    same = "✅ SAME" if score >= THRESHOLD else "❌ DIFF"
    print(f"{rank}. {os.path.basename(gallery_paths[idx])} | sim={score:.3f} {same}")

# ------------------ visualization ------------------
fig, axes = plt.subplots(1, TOP_K + 1, figsize=(4 * (TOP_K + 1), 4))

# Query image
axes[0].imshow(query_img_pil)
axes[0].set_title("QUERY")
axes[0].axis("off")

# Retrieved images
for i, (score, idx) in enumerate(zip(topk_vals, topk_idx), start=1):
    img_path = gallery_paths[idx]
    img = Image.open(img_path).convert("RGB")

    axes[i].imshow(img)
    axes[i].set_title(f"sim={score:.2f}")
    axes[i].axis("off")

plt.tight_layout()
plt.show()
