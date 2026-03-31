from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms


@dataclass(slots=True)
class FashionDataConfig:
    seed: int = 42
    data_root: str = "data"
    batch_size: int = 128
    num_workers: int = 0
    val_ratio: float = 0.1
    download: bool = True
    fallback_to_fake_data: bool = False
    train_subset: int | None = None
    val_subset: int | None = None
    test_subset: int | None = None


def maybe_limit_dataset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None:
        return dataset
    limit = min(limit, len(dataset))
    return Subset(dataset, range(limit))


def build_fashion_mnist_loaders(config: FashionDataConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    try:
        trainval_dataset = datasets.FashionMNIST(
            root=config.data_root,
            train=True,
            transform=transform,
            download=config.download,
        )
        test_dataset = datasets.FashionMNIST(
            root=config.data_root,
            train=False,
            transform=transform,
            download=config.download,
        )
    except RuntimeError:
        if not config.fallback_to_fake_data:
            raise
        trainval_dataset = datasets.FakeData(
            size=6_000,
            image_size=(1, 28, 28),
            num_classes=10,
            transform=transform,
        )
        test_dataset = datasets.FakeData(
            size=1_000,
            image_size=(1, 28, 28),
            num_classes=10,
            transform=transform,
        )
        print("[Fashion-GDN] Fashion-MNIST download unavailable, falling back to FakeData for smoke testing.")

    val_size = int(len(trainval_dataset) * config.val_ratio)
    train_size = len(trainval_dataset) - val_size
    generator = torch.Generator().manual_seed(config.seed)
    train_dataset, val_dataset = random_split(trainval_dataset, [train_size, val_size], generator=generator)

    train_dataset = maybe_limit_dataset(train_dataset, config.train_subset)
    val_dataset = maybe_limit_dataset(val_dataset, config.val_subset)
    test_dataset = maybe_limit_dataset(test_dataset, config.test_subset)

    common_loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **common_loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **common_loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **common_loader_kwargs)
    return train_loader, val_loader, test_loader
