from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from spring2026_algorithms.mlp.model import IrisMLP, cross_entropy_from_probs
from spring2026_algorithms.utils.common import ensure_dir, save_json, set_seed
from spring2026_algorithms.utils.plotting import save_training_curves


@dataclass(slots=True)
class IrisTrainConfig:
    seed: int = 42
    test_size: float = 0.2
    batch_size: int = 16
    hidden_dim: int = 32
    learning_rate: float = 1e-2
    weight_decay: float = 0.0
    epochs: int = 120
    artifact_dir: str = "artifacts/iris_mlp"


def build_iris_dataloaders(config: IrisTrainConfig) -> tuple[DataLoader, DataLoader]:
    features, labels = load_iris(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        labels,
        test_size=config.test_size,
        random_state=config.seed,
        stratify=labels,
    )

    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)

    train_dataset = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(test_x, dtype=torch.float32),
        torch.tensor(test_y, dtype=torch.long),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )
    return train_loader, test_loader


def evaluate(model: IrisMLP, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in loader:
            logits, probabilities = model(features, return_logits=True)
            loss = cross_entropy_from_probs(probabilities, labels)
            losses.append(loss.item())
            predictions = logits.argmax(dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return float(np.mean(losses)), correct / total


def train_iris_model(config_dict: dict) -> dict[str, float | list[float]]:
    config = IrisTrainConfig(**config_dict)
    set_seed(config.seed)
    artifact_dir = ensure_dir(config.artifact_dir)

    train_loader, test_loader = build_iris_dataloaders(config)
    model = IrisMLP(hidden_dim=config.hidden_dim)
    optimizer = torch.optim.Adam(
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

    for epoch in range(config.epochs):
        model.train()
        batch_losses: list[float] = []
        correct = 0
        total = 0
        for features, labels in train_loader:
            logits, probabilities = model(features, return_logits=True)
            loss = cross_entropy_from_probs(probabilities, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)

        train_loss = float(np.mean(batch_losses))
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, test_loader)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (epoch + 1) % 20 == 0 or epoch == 0 or epoch + 1 == config.epochs:
            print(
                f"[Iris] epoch={epoch + 1:03d} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

    final_metrics = {
        "test_accuracy": history["val_acc"][-1],
        "best_test_accuracy": max(history["val_acc"]),
        "best_epoch": int(np.argmax(history["val_acc"])) + 1,
    }

    torch.save(model.state_dict(), artifact_dir / "iris_mlp.pt")
    save_json(
        {
            "config": config_dict,
            "history": history,
            "metrics": final_metrics,
        },
        artifact_dir / "results.json",
    )
    save_training_curves(
        history,
        artifact_dir / "training_curves.png",
        title="Iris MLP Training",
    )
    print(f"[Iris] final_test_accuracy={final_metrics['test_accuracy']:.4f}")
    return {
        **final_metrics,
        "history": history,
    }
