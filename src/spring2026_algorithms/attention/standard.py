from __future__ import annotations

import math

import torch
from torch import nn


def build_causal_mask(
    query_len: int,
    key_len: int,
    device: torch.device,
    past_len: int = 0,
) -> torch.Tensor:
    query_positions = past_len + torch.arange(query_len, device=device)
    key_positions = torch.arange(key_len, device=device)
    return key_positions.view(1, 1, 1, key_len) > query_positions.view(1, 1, query_len, 1)


class StandardMHA(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = tensor.shape
        tensor = tensor.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return tensor.transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = tensor.shape
        tensor = tensor.transpose(1, 2).contiguous()
        return tensor.view(batch_size, seq_len, self.hidden_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        queries = self._split_heads(self.q_proj(hidden_states))
        keys = self._split_heads(self.k_proj(hidden_states))
        values = self._split_heads(self.v_proj(hidden_states))

        past_len = 0
        if past_key_values is not None:
            past_keys, past_values = past_key_values
            past_len = past_keys.size(2)
            keys = torch.cat([past_keys, keys], dim=2)
            values = torch.cat([past_values, values], dim=2)

        attn_scores = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if is_causal:
            mask = build_causal_mask(
                query_len=queries.size(2),
                key_len=keys.size(2),
                device=hidden_states.device,
                past_len=past_len,
            )
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, values)
        output = self.o_proj(self._merge_heads(attn_output))

        new_cache = (keys, values) if use_cache else None
        return output, new_cache
