import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

#Transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean = [0.485, 0.456, 0.406],
        std = [0.229, 0.224, 0.225]
    )
])

#datasets
train_dataset = datasets.OxfordIIITPet(
    root = "../data", split = "trainval",
    target_types = "binary-category",
    transform = transform,
    download = True
)



# DataLoader
train_loader =  DataLoader(
    train_dataset,
    batch_size = 8,
    shuffle=True,
    num_workers = 2
)

# Sanity Check
if __name__ == "__main__":
    images, lables = next(iter(train_loader))
    print("Images:", images.shape)
    print("Labels:", lables)


