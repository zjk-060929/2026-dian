from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from spring2026_algorithms.gdn.data import FashionDataConfig, build_fashion_mnist_loaders
from spring2026_algorithms.gdn.model import FashionGDNClassifier
from spring2026_algorithms.utils.common import (
    ensure_dir,
    get_device,
    save_json,
    set_seed,
)
from spring2026_algorithms.utils.plotting import save_training_curves


@dataclass(slots=True)
class FashionGDNTrainConfig:
    seed: int = 42
    data_root: str = "data"
    batch_size: int = 128
    num_workers: int = 0
    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    image_size: int = 28
    patch_size: int = 7
    hidden_dim: int = 64
    num_blocks: int = 3
    mlp_ratio: float = 2.0
    dropout: float = 0.1
    num_classes: int = 10
    val_ratio: float = 0.1
    use_positional_embedding: bool = True
    download: bool = True
    fallback_to_fake_data: bool = False
    artifact_dir: str = "artifacts/fashion_gdn"
    device: str = "auto"
    train_subset: int | None = None
    val_subset: int | None = None
    test_subset: int | None = None
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    max_test_batches: int | None = None


def build_model(config: FashionGDNTrainConfig) -> FashionGDNClassifier:
    return FashionGDNClassifier(
        image_size=config.image_size,
        patch_size=config.patch_size,
        hidden_dim=config.hidden_dim,
        num_blocks=config.num_blocks,
        mlp_ratio=config.mlp_ratio,
        dropout=config.dropout,
        num_classes=config.num_classes,
        use_positional_embedding=config.use_positional_embedding,
    )


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        if training:
            loss.backward()
            optimizer.step()

        losses.append(loss.item())
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += labels.size(0)

    return float(np.mean(losses)), correct / total


def train_fashion_gdn(config_dict: dict[str, Any]) -> dict[str, Any]:
    config = FashionGDNTrainConfig(**config_dict)
    set_seed(config.seed)
    artifact_dir = ensure_dir(config.artifact_dir)
    device = get_device(config.device)

    data_config = FashionDataConfig(
        seed=config.seed,
        data_root=config.data_root,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_ratio=config.val_ratio,
        download=config.download,
        fallback_to_fake_data=config.fallback_to_fake_data,
        train_subset=config.train_subset,
        val_subset=config.val_subset,
        test_subset=config.test_subset,
    )
    train_loader, val_loader, test_loader = build_fashion_mnist_loaders(data_config)

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_path = artifact_dir / "best_gdn.pt"

    for epoch in range(config.epochs):
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            max_batches=config.max_train_batches,
        )
        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            max_batches=config.max_val_batches,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[Fashion-GDN] epoch={epoch + 1:03d} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(config),
                    "best_val_acc": best_val_acc,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc = run_epoch(
        model,
        test_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        max_batches=config.max_test_batches,
    )

    metrics = {
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "device": str(device),
    }

    save_training_curves(
        history,
        artifact_dir / "training_curves.png",
        title="Fashion-MNIST Gated DeltaNet",
    )
    save_json(
        {
            "config": asdict(config),
            "history": history,
            "metrics": metrics,
        },
        artifact_dir / "results.json",
    )
    print(f"[Fashion-GDN] best_val_acc={best_val_acc:.4f} test_acc={test_acc:.4f}")
    return {
        "history": history,
        "metrics": metrics,
    }


def evaluate_fashion_gdn(config_dict: dict[str, Any], checkpoint_path: str | None = None) -> dict[str, Any]:
    config = FashionGDNTrainConfig(**config_dict)
    device = get_device(config.device)
    artifact_dir = Path(config.artifact_dir)
    checkpoint_path = checkpoint_path or str(artifact_dir / "best_gdn.pt")

    data_config = FashionDataConfig(
        seed=config.seed,
        data_root=config.data_root,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_ratio=config.val_ratio,
        download=config.download,
        fallback_to_fake_data=config.fallback_to_fake_data,
        train_subset=config.train_subset,
        val_subset=config.val_subset,
        test_subset=config.test_subset,
    )
    _, _, test_loader = build_fashion_mnist_loaders(data_config)

    model = build_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = run_epoch(
        model,
        test_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        max_batches=config.max_test_batches,
    )
    result = {
        "checkpoint_path": checkpoint_path,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "device": str(device),
    }
    print(f"[Fashion-GDN Eval] test_loss={test_loss:.4f} test_acc={test_acc:.4f}")
    return result
