from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spring2026_algorithms.gdn.layers import GatedDeltaNet


def main() -> None:
    torch.manual_seed(42)
    layer = GatedDeltaNet(hidden_dim=16)
    hidden_states = torch.randn(2, 6, 16)

    full_output, full_state = layer(hidden_states, return_state=True)
    state = layer.init_state(batch_size=2, device=hidden_states.device, dtype=hidden_states.dtype)
    outputs = []
    for step in range(hidden_states.size(1)):
        output, state = layer.recurrent_step(hidden_states[:, step], state)
        outputs.append(output)
    recurrent_output = torch.stack(outputs, dim=1)

    max_output_diff = (full_output - recurrent_output).abs().max().item()
    max_state_diff = (full_state - state).abs().max().item()
    result = {
        "input_shape": list(hidden_states.shape),
        "output_shape": list(full_output.shape),
        "max_output_diff": max_output_diff,
        "max_state_diff": max_state_diff,
    }

    artifact_dir = ROOT / "artifacts" / "gdn_equivalence"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with (artifact_dir / "equivalence.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    print("[GDN Equivalence]", result)


if __name__ == "__main__":
    main()
