"""Dataset BloodMNIST (224x224) + augmentacje. Normalizacja liczona WYLACZNIE na zbiorze train."""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T

CLASSES = ["basophil", "eosinophil", "erythroblast", "immature granulocyte",
           "lymphocyte", "monocyte", "neutrophil", "platelet"]


def load_npz(path):
    d = np.load(path)
    return {s: (d[f"{s}_images"], d[f"{s}_labels"].ravel().astype(np.int64))
            for s in ("train", "val", "test")}


def train_stats(images):
    s = np.zeros(3); s2 = np.zeros(3); n = 0
    for i in range(0, len(images), 512):  # po paczkach, zeby nie zajac RAM
        x = images[i:i + 512].astype(np.float64) / 255.0
        s += x.sum((0, 1, 2)); s2 += (x ** 2).sum((0, 1, 2)); n += x.shape[0] * x.shape[1] * x.shape[2]
    mean = s / n
    return mean.tolist(), np.sqrt(s2 / n - mean ** 2).tolist()


class BloodDS(Dataset):
    def __init__(self, images, labels, tf):
        self.x, self.y, self.tf = images, labels, tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = torch.from_numpy(self.x[i]).permute(2, 0, 1)  # uint8 [3,H,W]
        return self.tf(img), int(self.y[i])


def make_tf(mean, std, train):
    norm = [T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    if not train:
        return T.Compose(norm)
    aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(30),
           T.ColorJitter(0.2, 0.2, 0.2, 0.02)]
    return T.Compose(aug + norm)


def loaders(path, batch=64, workers=2):
    data = load_npz(path)
    mean, std = train_stats(data["train"][0])
    out = {}
    for s, (x, y) in data.items():
        out[s] = DataLoader(BloodDS(x, y, make_tf(mean, std, s == "train")), batch_size=batch,
                            shuffle=(s == "train"), num_workers=workers, pin_memory=True)
    return out, mean, std
