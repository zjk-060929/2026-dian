from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GatedDeltaNet(nn.Module):
    """A simple recurrent Gated DeltaNet core operator."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.alpha_proj = nn.Linear(hidden_dim, 1)
        self.beta_proj = nn.Linear(hidden_dim, 1)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, self.hidden_dim, device=device, dtype=dtype)

    def recurrent_step(
        self,
        token: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = token.size(0)
        eye = torch.eye(self.hidden_dim, device=token.device, dtype=token.dtype).expand(batch_size, -1, -1)

        queries = F.normalize(self.q_proj(token), dim=-1)
        keys = F.normalize(self.k_proj(token), dim=-1)
        values = self.v_proj(token)
        alpha = torch.sigmoid(self.alpha_proj(token))
        beta = torch.sigmoid(self.beta_proj(token))
        gate = torch.sigmoid(self.gate_proj(token))

        kk_t = keys.unsqueeze(-1) @ keys.unsqueeze(-2)
        vk_t = values.unsqueeze(-1) @ keys.unsqueeze(-2)
        transition = eye - beta.unsqueeze(-1) * kk_t

        new_state = alpha.unsqueeze(-1) * torch.matmul(state, transition) + beta.unsqueeze(-1) * vk_t
        output = torch.matmul(new_state, queries.unsqueeze(-1)).squeeze(-1)
        output = gate * output
        return output, new_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError("Input hidden dimension mismatch.")

        state = (
            initial_state
            if initial_state is not None
            else self.init_state(batch_size, hidden_states.device, hidden_states.dtype)
        )

        outputs = []
        for step in range(seq_len):
            output, state = self.recurrent_step(hidden_states[:, step], state)
            outputs.append(output)

        stacked = torch.stack(outputs, dim=1)
        if return_state:
            return stacked, state
        return stacked


class GDNBlock(nn.Module):
    def __init__(self, hidden_dim: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gdn = GatedDeltaNet(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.gdn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states
