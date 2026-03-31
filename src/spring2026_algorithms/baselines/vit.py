from __future__ import annotations

import torch
from torch import nn

from spring2026_algorithms.gdn.model import PatchEmbedding


class FashionViTClassifier(nn.Module):
    def __init__(
        self,
        image_size: int = 28,
        patch_size: int = 7,
        hidden_dim: int = 32,
        num_blocks: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        num_classes: int = 10,
        use_positional_embedding: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            hidden_dim=hidden_dim,
        )
        self.use_positional_embedding = use_positional_embedding
        if use_positional_embedding:
            self.position_embedding = nn.Parameter(
                torch.zeros(1, self.patch_embed.num_patches, hidden_dim)
            )
        else:
            self.register_parameter("position_embedding", None)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=int(hidden_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)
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
        hidden_states = self.encoder(hidden_states)
        hidden_states = self.norm(hidden_states)
        pooled = hidden_states.mean(dim=1)
        return self.head(pooled)
