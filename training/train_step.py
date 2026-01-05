import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from dataset_test import train_loader

#    device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#model 

model = models.mobilenet_v2(
    weights = models.MobileNet_V2_Weights.DEFAULT
)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    2
)

model = model.to(device)

#loss + optims
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr =1e-4)

for step, (image, labels) in enumerate(train_loader):
    images = image.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step} | Loss {loss.item():.4f}")
        #break no full epoch
        if step == 200:
            break 
