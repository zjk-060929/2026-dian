from __future__ import annotations

import math

import torch
from torch import nn

from spring2026_algorithms.attention.standard import build_causal_mask


class GroupedQueryAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads.")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_dim // num_heads
        self.kv_group_size = num_heads // num_kv_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * self.head_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

    def _split_heads(self, tensor: torch.Tensor, num_heads: int) -> torch.Tensor:
        batch_size, seq_len, _ = tensor.shape
        tensor = tensor.view(batch_size, seq_len, num_heads, self.head_dim)
        return tensor.transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = tensor.shape
        tensor = tensor.transpose(1, 2).contiguous()
        return tensor.view(batch_size, seq_len, self.hidden_dim)

    def _expand_kv(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.num_kv_heads == self.num_heads:
            return tensor
        return tensor.repeat_interleave(self.kv_group_size, dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        queries = self._split_heads(self.q_proj(hidden_states), self.num_heads)
        keys = self._split_heads(self.k_proj(hidden_states), self.num_kv_heads)
        values = self._split_heads(self.v_proj(hidden_states), self.num_kv_heads)

        past_len = 0
        if past_key_values is not None:
            past_keys, past_values = past_key_values
            past_len = past_keys.size(2)
            keys = torch.cat([past_keys, keys], dim=2)
            values = torch.cat([past_values, values], dim=2)

        expanded_keys = self._expand_kv(keys)
        expanded_values = self._expand_kv(values)
        attn_scores = torch.matmul(queries, expanded_keys.transpose(-1, -2)) / math.sqrt(self.head_dim)

        if is_causal:
            mask = build_causal_mask(
                query_len=queries.size(2),
                key_len=expanded_keys.size(2),
                device=hidden_states.device,
                past_len=past_len,
            )
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, expanded_values)
        output = self.o_proj(self._merge_heads(attn_output))
        new_cache = (keys, values) if use_cache else None
        return output, new_cache
