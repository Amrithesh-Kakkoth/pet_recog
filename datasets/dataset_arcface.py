import os
from PIL import Image
from torch.utils.data import Dataset

class ArcFaceDataset(Dataset):
    def __init__(self, root_dir, transform = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.root_dir = os.path.abspath(os.path.join(base_dir, root_dir))
        self.transform = transform

        assert os.path.isdir(self.root_dir), f"Dataset not found:{self.root_dir}"

        self.samples =[]
        self.identity_map = {}

        identities = sorted(
            d for  d in (os.listdir(self.root_dir))
            if os.path.isdir(os.path.join(self.root_dir, d))             
            )

        for idx, identity in enumerate(identities):
            identity_path = os.path.join(self.root_dir, identity)
            if not os.path.isdir(identity_path):
                continue
            
            self.identity_map[identity] = idx
        
            for img_name in os.listdir(identity_path):
                if img_name.lower().endswith((".jpg")):
                    img_path =os.path.join(identity_path, img_name)
                    self.samples.append((img_path, idx))

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        img_path, label = self.samples[index]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label
#sanity check
if __name__ == "__main__":
    dataset = ArcFaceDataset("../data/arcface", transform = None)
    print(len(dataset))
    print(dataset.identity_map)
