from __future__ import annotations

import torch
from torch import nn


class ManualSoftmax(nn.Module):
    """Numerically stable softmax implemented with low-level tensor ops."""

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        shifted = logits - logits.max(dim=-1, keepdim=True).values
        exp_logits = torch.exp(shifted)
        return exp_logits / exp_logits.sum(dim=-1, keepdim=True)


def cross_entropy_from_probs(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    clipped = probabilities.clamp_min(eps)
    log_probs = torch.log(clipped)
    gathered = log_probs.gather(dim=1, index=targets.unsqueeze(1))
    return -gathered.mean()


class IrisMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 32,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, num_classes)
        self.softmax = ManualSoftmax()

    def forward(
        self,
        inputs: torch.Tensor,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden_states = torch.relu(self.hidden(inputs))
        logits = self.output(hidden_states)
        probabilities = self.softmax(logits)
        if return_logits:
            return logits, probabilities
        return probabilities

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward(inputs).argmax(dim=-1)
