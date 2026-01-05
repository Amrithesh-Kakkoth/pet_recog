import torch
import torch.nn as nn
from arcface import ArcFaceHead

torch.manual_seed(0)

batch_size = 4
embedding_dim = 1280
num_classes = 3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embeddings = torch.randn(batch_size, embedding_dim, device =device)

labels = torch.tensor([0,1,2,1], device = device)

arcface = ArcFaceHead(
    in_features=embedding_dim,
    num_classes = num_classes,
    s= 30.0,
    m= 0.5
).to(device)

criterion = nn.CrossEntropyLoss()

logits = arcface(embeddings, labels)
loss = criterion(logits, labels)

print("Logits shape:", logits.shape)
print("Loss:", loss.item())
print("Any NaNs:", torch.isnan(logits).any().item())


loss.backward()

grad_norm = arcface.weight.grad.norm().item()

print("Gradient norm (ArcFace weights):", grad_norm)
