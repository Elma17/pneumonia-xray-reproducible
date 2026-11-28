"""PneumoniaMNIST data loading.

PneumoniaMNIST (MedMNIST v2) is derived from the pediatric chest X-ray
dataset of Kermany et al. (2018): 5,856 images, labels 0 = normal,
1 = pneumonia. MedMNIST ships an official train/val/test split, which we
use unchanged so our numbers are comparable to the MedMNIST benchmark.
"""

import medmnist
import torch
from medmnist import INFO
from torch.utils.data import DataLoader
from torchvision import transforms

from .reproducibility import seed_worker

DATA_FLAG = "pneumoniamnist"


def build_transforms(train: bool) -> transforms.Compose:
    # Images are grayscale in [0, 255]. ToTensor scales to [0, 1];
    # Normalize(0.5, 0.5) maps to [-1, 1].
    # Augmentation is mild on purpose: a chest X-ray must stay anatomically
    # plausible, so no vertical flips (the heart would move to the wrong side
    # of the body / the diaphragm would be on top).
    t = []
    if train:
        t += [
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        ]
    t += [transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
    return transforms.Compose(t)


def get_datasets(size: int = 64, root: str = "./data"):
    import os

    os.makedirs(root, exist_ok=True)
    DataClass = getattr(medmnist, INFO[DATA_FLAG]["python_class"])
    kw = dict(size=size, root=root, download=True)
    train = DataClass(split="train", transform=build_transforms(True), **kw)
    val = DataClass(split="val", transform=build_transforms(False), **kw)
    test = DataClass(split="test", transform=build_transforms(False), **kw)
    return train, val, test


def get_loaders(size, batch_size, generator, num_workers=2, root="./data", subset=None):
    """Return train/val/test DataLoaders.

    `subset` (int) keeps only the first N images of each split. It is only
    for quick smoke tests on a laptop and is never used for reported results.
    """
    train, val, test = get_datasets(size, root)
    if subset:
        train, val, test = (torch.utils.data.Subset(d, range(min(subset, len(d)))) for d in (train, val, test))

    common = dict(batch_size=batch_size, num_workers=num_workers, worker_init_fn=seed_worker)
    return (
        DataLoader(train, shuffle=True, generator=generator, **common),
        DataLoader(val, shuffle=False, **common),
        DataLoader(test, shuffle=False, **common),
    )
