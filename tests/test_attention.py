from __future__ import annotations

import unittest

import torch

from spring2026_algorithms.attention.gqa import GroupedQueryAttention
from spring2026_algorithms.attention.standard import StandardMHA


class TestAttentionModules(unittest.TestCase):
    def test_standard_mha_shape(self) -> None:
        layer = StandardMHA(hidden_dim=32, num_heads=4)
        hidden_states = torch.randn(2, 8, 32)
        output, cache = layer(hidden_states, use_cache=True)
        self.assertEqual(tuple(output.shape), (2, 8, 32))
        self.assertIsNotNone(cache)
        assert cache is not None
        self.assertEqual(tuple(cache[0].shape), (2, 4, 8, 8))

    def test_kv_cache_growth(self) -> None:
        layer = StandardMHA(hidden_dim=32, num_heads=4)
        prefix = torch.randn(2, 10, 32)
        _, cache = layer(prefix, use_cache=True)
        assert cache is not None
        token = torch.randn(2, 1, 32)
        _, cache = layer(token, past_key_values=cache, use_cache=True)
        assert cache is not None
        self.assertEqual(cache[0].size(2), 11)
        self.assertEqual(cache[1].size(2), 11)

    def test_gqa_variants_keep_output_shape(self) -> None:
        hidden_states = torch.randn(2, 6, 32)
        for num_kv_heads in [4, 2, 1]:
            layer = GroupedQueryAttention(hidden_dim=32, num_heads=4, num_kv_heads=num_kv_heads)
            output, cache = layer(hidden_states, use_cache=True)
            self.assertEqual(tuple(output.shape), (2, 6, 32))
            self.assertIsNotNone(cache)


if __name__ == "__main__":
    unittest.main()
