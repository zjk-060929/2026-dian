from __future__ import annotations

import unittest

import torch

from spring2026_algorithms.gdn.layers import GatedDeltaNet
from spring2026_algorithms.gdn.model import FashionGDNClassifier


class TestGDNModules(unittest.TestCase):
    def test_recurrent_output_shape(self) -> None:
        layer = GatedDeltaNet(hidden_dim=16)
        hidden_states = torch.randn(2, 5, 16)
        output, state = layer(hidden_states, return_state=True)
        self.assertEqual(tuple(output.shape), (2, 5, 16))
        self.assertEqual(tuple(state.shape), (2, 16, 16))

    def test_stepwise_matches_forward(self) -> None:
        torch.manual_seed(42)
        layer = GatedDeltaNet(hidden_dim=8)
        hidden_states = torch.randn(2, 4, 8)
        full_output, final_state = layer(hidden_states, return_state=True)

        state = layer.init_state(batch_size=2, device=hidden_states.device, dtype=hidden_states.dtype)
        outputs = []
        for step in range(hidden_states.size(1)):
            output, state = layer.recurrent_step(hidden_states[:, step], state)
            outputs.append(output)
        stepwise_output = torch.stack(outputs, dim=1)

        self.assertTrue(torch.allclose(full_output, stepwise_output, atol=1e-6))
        self.assertTrue(torch.allclose(final_state, state, atol=1e-6))

    def test_fashion_classifier_shape(self) -> None:
        model = FashionGDNClassifier(hidden_dim=32, num_blocks=2, patch_size=7)
        images = torch.randn(2, 1, 28, 28)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 10))


if __name__ == "__main__":
    unittest.main()
