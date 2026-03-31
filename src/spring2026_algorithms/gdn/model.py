from __future__ import annotations

import torch
from torch import nn

from spring2026_algorithms.gdn.layers import GDNBlock


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        image_size: int = 28,
        patch_size: int = 7,
        in_channels: int = 1,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size.")
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = self.proj(images)
        return patches.flatten(2).transpose(1, 2)


class FashionGDNClassifier(nn.Module):
    def __init__(
        self,
        image_size: int = 28,
        patch_size: int = 7,
        hidden_dim: int = 64,
        num_blocks: int = 3,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        num_classes: int = 10,
        use_positional_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            hidden_dim=hidden_dim,
        )
        self.dropout = nn.Dropout(dropout)
        self.use_positional_embedding = use_positional_embedding
        if use_positional_embedding:
            self.position_embedding = nn.Parameter(
                torch.zeros(1, self.patch_embed.num_patches, hidden_dim)
            )
        else:
            self.register_parameter("position_embedding", None)

        self.blocks = nn.ModuleList(
            [GDNBlock(hidden_dim=hidden_dim, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(num_blocks)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        if self.position_embedding is not None:
            nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        hidden_states = self.patch_embed(images)
        if self.position_embedding is not None:
            hidden_states = hidden_states + self.position_embedding
        hidden_states = self.dropout(hidden_states)
        for block in self.blocks:
            hidden_states = block(hidden_states)
        hidden_states = self.norm(hidden_states)
        pooled = hidden_states.mean(dim=1)
        return self.head(pooled)
