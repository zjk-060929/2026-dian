from __future__ import annotations

import unittest

import torch

from spring2026_algorithms.mlp.model import IrisMLP, ManualSoftmax, cross_entropy_from_probs


class TestManualSoftmax(unittest.TestCase):
    def test_probabilities_sum_to_one(self) -> None:
        layer = ManualSoftmax()
        logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        probabilities = layer(logits)
        ones = torch.ones(probabilities.size(0))
        self.assertTrue(torch.allclose(probabilities.sum(dim=-1), ones, atol=1e-6))

    def test_cross_entropy_is_positive(self) -> None:
        model = IrisMLP(hidden_dim=8)
        inputs = torch.randn(5, 4)
        labels = torch.tensor([0, 1, 2, 1, 0])
        probabilities = model(inputs)
        loss = cross_entropy_from_probs(probabilities, labels)
        self.assertGreater(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
