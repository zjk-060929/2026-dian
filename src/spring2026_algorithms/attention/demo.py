from __future__ import annotations

from dataclasses import dataclass

import torch

from spring2026_algorithms.attention.gqa import GroupedQueryAttention
from spring2026_algorithms.attention.standard import StandardMHA
from spring2026_algorithms.utils.common import ensure_dir, save_json, set_seed


@dataclass(slots=True)
class AttentionDemoConfig:
    seed: int = 42
    batch_size: int = 2
    seq_len: int = 8
    hidden_dim: int = 32
    num_heads: int = 4
    num_kv_heads: int = 2
    initial_seq_len: int = 10
    decode_steps: int = 5
    artifact_dir: str = "artifacts/attention"


def run_attention_demos(config_dict: dict) -> dict:
    config = AttentionDemoConfig(**config_dict)
    set_seed(config.seed)
    artifact_dir = ensure_dir(config.artifact_dir)

    standard_mha = StandardMHA(config.hidden_dim, config.num_heads)
    batch = torch.randn(config.batch_size, config.seq_len, config.hidden_dim)
    standard_output, _ = standard_mha(batch, use_cache=False)
    print(
        "[Attention] StandardMHA input shape:",
        tuple(batch.shape),
        "output shape:",
        tuple(standard_output.shape),
    )

    cache_demo = []
    initial_sequence = torch.randn(config.batch_size, config.initial_seq_len, config.hidden_dim)
    _, cache = standard_mha(initial_sequence, use_cache=True)
    assert cache is not None

    for step in range(1, config.decode_steps + 1):
        token = torch.randn(config.batch_size, 1, config.hidden_dim)
        output, cache = standard_mha(token, past_key_values=cache, use_cache=True)
        assert cache is not None
        cache_shape = {
            "step": step,
            "query_shape": list(token.shape),
            "output_shape": list(output.shape),
            "key_cache_shape": list(cache[0].shape),
            "value_cache_shape": list(cache[1].shape),
        }
        cache_demo.append(cache_shape)
        print(
            f"[KV-Cache] step={step} query={tuple(token.shape)} "
            f"K={tuple(cache[0].shape)} V={tuple(cache[1].shape)}"
        )

    variants = {}
    for kv_heads in [config.num_heads, config.num_kv_heads, 1]:
        layer = GroupedQueryAttention(
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            num_kv_heads=kv_heads,
        )
        output, cache = layer(batch, use_cache=True)
        assert cache is not None
        name = (
            "MHA"
            if kv_heads == config.num_heads
            else "MQA"
            if kv_heads == 1
            else "GQA"
        )
        variants[name] = {
            "num_kv_heads": kv_heads,
            "output_shape": list(output.shape),
            "key_cache_shape": list(cache[0].shape),
            "value_cache_shape": list(cache[1].shape),
        }
        print(
            f"[{name}] kv_heads={kv_heads} output={tuple(output.shape)} "
            f"cache={tuple(cache[0].shape)}"
        )

    result = {
        "standard_mha": {
            "input_shape": list(batch.shape),
            "output_shape": list(standard_output.shape),
        },
        "kv_cache_demo": cache_demo,
        "variants": variants,
    }
    save_json(result, artifact_dir / "attention_demo.json")
    return result
