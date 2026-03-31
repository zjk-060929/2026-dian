from __future__ import annotations

import unittest

import torch

from spring2026_algorithms.baselines.vit import FashionViTClassifier


class TestBaselines(unittest.TestCase):
    def test_vit_classifier_shape(self) -> None:
        model = FashionViTClassifier(hidden_dim=32, num_blocks=2, patch_size=7, num_heads=4)
        images = torch.randn(2, 1, 28, 28)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 10))


if __name__ == "__main__":
    unittest.main()
