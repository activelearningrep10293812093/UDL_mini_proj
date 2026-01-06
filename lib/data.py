# data.py
from pathlib import Path
import random

import torch
from torch.utils.data import random_split, DataLoader, Subset, Dataset, ConcatDataset
from torchvision import datasets, transforms

def _get_mnist_datasets(
    data_dir: str = "./data",
    pool_size: int = 10_000,
    val_size: int = 100,
    augment: bool = True,
    seed: int = 0,
):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    norm = transforms.Normalize((0.1307,), (0.3081,))

    if augment:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            norm,
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), shear=5),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            norm,
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        norm,
    ])

    full_train = datasets.MNIST(
        data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )

    test_ds = datasets.MNIST(
        data_dir,
        train=False,
        download=True,
        transform=test_transform,
    )

    train_size = len(full_train) - val_size
    g = torch.Generator().manual_seed(seed)
    pool_ds, val_ds = random_split(full_train, [train_size, val_size], generator=g)

    if pool_size < len(pool_ds):
        pool_ds, _ = random_split(pool_ds, [pool_size, len(pool_ds) - pool_size], generator=g)

    return pool_ds, val_ds, test_ds

def _get_targets(dataset) -> torch.Tensor:
    if hasattr(dataset, "targets"):
        return torch.as_tensor(dataset.targets)

    if isinstance(dataset, Subset) and hasattr(dataset.dataset, "targets"):
        return torch.as_tensor(dataset.dataset.targets)[dataset.indices]

    return torch.tensor([y for _,y in dataset])

def _get_balanced_indices(dataset, num_classes=10, per_class=2) -> torch.Tensor:
    targets = _get_targets(dataset)


    balanced_indices = []

    for c in range(num_classes):
        pos = (targets == c).nonzero(as_tuple=True)[0]
        if pos.numel() < per_class:
            raise ValueError(f"Not enough examples for {per_class} per class!")

        perm = torch.randperm(pos.numel())
        balanced_indices.append(pos[perm[:per_class]])

    balanced_indices = torch.cat(balanced_indices, dim=0)

    return balanced_indices

def _balanced_loader(pool_loader: DataLoader, batch_size=64, per_class=2):
    working_dataset = Subset(pool_loader.dataset, _get_balanced_indices(pool_loader.dataset, per_class=per_class))
    return torch.utils.data.DataLoader(
    working_dataset,
    batch_size=batch_size,
    shuffle=True,
    pin_memory=True)

def get_mnist_loaders(
    data_dir: str = "./data",
    batch_size: int = 512,
    pool_size: int = 10_000,
    val_size: int = 100,
    augment: bool = True,
    seed: int = 0,
    num_workers: int = 4,
    per_class: int = 2
):
    pool_ds, val_ds, test_ds = _get_mnist_datasets(
        data_dir=data_dir,
        pool_size=pool_size,
        val_size=val_size,
        augment=augment,
        seed=seed,
    )

    pool_loader = DataLoader(pool_ds, batch_size=batch_size, shuffle=False, # V IMPORTANT
                             num_workers=num_workers, persistent_workers=(num_workers > 0),
                             pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=True,
                            num_workers=num_workers, persistent_workers=(num_workers > 0),
                            pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, persistent_workers=(num_workers > 0),
                             pin_memory=True)
    working_loader = _balanced_loader(pool_loader, per_class=per_class)

    return pool_loader, val_loader, test_loader, working_loader

def siamese_loader(dataloader: DataLoader, shuffle=True):
    return DataLoader(
        SiameseDataset(dataloader.dataset),
        batch_size=dataloader.batch_size,
        shuffle=shuffle,
        num_workers=dataloader.num_workers,
        persistent_workers=(dataloader.num_workers > 0),
        pin_memory=True
    )

def get_siamese_loaders(working_loader, val_loader, test_loader):
    siamese_working_loader = siamese_loader(working_loader)
    siamese_val_loader = siamese_loader(val_loader)
    siamese_test_loader = siamese_loader(test_loader, shuffle=False)

    return siamese_working_loader, siamese_val_loader, siamese_test_loader

def append_loader(loader: DataLoader, pool_loader: DataLoader, indices: list, batch_size=16, num_workers=0):
    if not isinstance(loader.dataset, Subset):
        raise TypeError("Loaders dataset must be a Subset object")

    current_indices = list(loader.dataset.indices)

    merged_indices = sorted(set(current_indices + indices))

    new_dataset = Subset(
        pool_loader.dataset,
        merged_indices
    )

    new_loader = torch.utils.data.DataLoader(
        new_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=True
    )

    return new_loader

def append_pseudo_loader(pseudo_loader: DataLoader, pool_loader: DataLoader, new_indices: list, new_labels, batch_size=16, num_workers=0):
    base_dataset = pool_loader.dataset

    # no pseudo loader yet → just build one from scratch
    if pseudo_loader is None or len(pseudo_loader.dataset) == 0:
        merged_indices = list(new_indices)
        merged_pseudo_labels = list(int(l) for l in new_labels)
    else:
        ds = pseudo_loader.dataset
        assert isinstance(ds, PseudoLabelDataset), "pseudo_loader must use PseudoLabelDataset"

        merged_indices = list(ds.indices) + list(new_indices)
        merged_pseudo_labels = ds.pseudo_labels + [int(l) for l in new_labels]

    new_dataset = PseudoLabelDataset(base_dataset, merged_indices, merged_pseudo_labels)

    new_loader = DataLoader(
        new_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=True,
    )
    return new_loader

class SiameseDataset(Dataset):
    def __init__(self, base_dataset):
        self.dataset = base_dataset

        labels = []
        for i in range(len(self.dataset)):
            _, y = self.dataset[i]
            labels.append(int(y))
        self.labels = torch.tensor(labels)

        self.label_to_indices = {}
        for idx, label in enumerate(self.labels):
            label = int(label)
            self.label_to_indices.setdefault(label, []).append(idx)

        self.classes = list(self.label_to_indices.keys())

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img1, label1 = self.dataset[idx]
        label1 = int(label1)

        same = random.random() < 0.5

        if same:
            idx2 = idx
            while idx2 == idx:
                idx2 = random.choice(self.label_to_indices[label1])
        else:
            neg_label = label1
            while neg_label == label1:
                neg_label = random.choice(self.classes)
            idx2 = random.choice(self.label_to_indices[neg_label])

        img2, label2 = self.dataset[idx2]
        return img1, img2, label1, label2

class PseudoLabelDataset(Dataset):
    def __init__(self, base_dataset, indices, pseudo_labels):
        """
        base_dataset: e.g. pool_loader.dataset
        indices: list[int] in base_dataset index space
        labels: list[int] or 1D tensor of same length (pseudo labels)
        """
        self.base = base_dataset
        self.indices = list(indices)
        self.pseudo_labels = pseudo_labels

        assert len(self.indices) == len(self.pseudo_labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        base_idx = self.indices[i]
        x, _ = self.base[base_idx]  # ignore true label
        y = self.pseudo_labels[i]
        return x, y