from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def save_training_curves(
    history: dict[str, list[float]],
    output_path: str | Path,
    title: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    marker = "o" if len(history["train_loss"]) <= 10 else None

    axes[0].plot(epochs, history["train_loss"], label="train", marker=marker)
    if history.get("val_loss"):
        axes[0].plot(epochs, history["val_loss"], label="val", marker=marker)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train", marker=marker)
    if history.get("val_acc"):
        axes[1].plot(epochs, history["val_acc"], label="val", marker=marker)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend()

    if len(history["train_loss"]) <= 10:
        epoch_ticks = list(epochs)
        axes[0].set_xticks(epoch_ticks)
        axes[1].set_xticks(epoch_ticks)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
