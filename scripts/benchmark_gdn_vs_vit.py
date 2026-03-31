from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spring2026_algorithms.baselines.vit import FashionViTClassifier
from spring2026_algorithms.gdn.model import FashionGDNClassifier


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_gdn(patch_size: int) -> FashionGDNClassifier:
    return FashionGDNClassifier(
        image_size=28,
        patch_size=patch_size,
        hidden_dim=32,
        num_blocks=2,
        mlp_ratio=2.0,
        dropout=0.1,
        num_classes=10,
        use_positional_embedding=True,
    )


def vit_candidates(patch_size: int) -> list[tuple[int, int]]:
    return [
        (16, 2),
        (24, 2),
        (32, 1),
        (32, 2),
        (40, 1),
        (48, 1),
    ]


def build_best_matched_vit(patch_size: int, target_params: int) -> tuple[FashionViTClassifier, dict]:
    best_model = None
    best_meta = None
    best_gap = None
    for hidden_dim, num_blocks in vit_candidates(patch_size):
        if hidden_dim % 4 != 0:
            continue
        model = FashionViTClassifier(
            image_size=28,
            patch_size=patch_size,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.1,
            num_classes=10,
            use_positional_embedding=True,
        )
        params = count_parameters(model)
        gap = abs(params - target_params)
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_model = model
            best_meta = {
                "hidden_dim": hidden_dim,
                "num_blocks": num_blocks,
                "params": params,
            }
    assert best_model is not None
    assert best_meta is not None
    return best_model, best_meta


def benchmark_forward(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    repeats: int = 6,
) -> dict:
    model = model.to(device)
    images = images.to(device)
    model.eval()

    with torch.no_grad():
        for _ in range(2):
            _ = model(images)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            _ = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)

        result = {
            "latency_ms_mean": statistics.mean(timings),
            "latency_ms_std": statistics.pstdev(timings),
        }
        if device.type == "cuda":
            result["peak_vram_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            result["peak_vram_mb"] = None
        return result


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifact_dir = ROOT / "artifacts" / "gdn_vs_vit_benchmark"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    patch_sizes = [14, 7, 4, 2, 1]
    results = {
        "device": str(device),
        "notes": (
            "If CUDA is unavailable, peak_vram_mb is null and the script reports CPU inference latency only."
        ),
        "benchmarks": [],
    }

    for patch_size in patch_sizes:
        gdn = build_gdn(patch_size)
        gdn_params = count_parameters(gdn)
        vit, vit_meta = build_best_matched_vit(patch_size, gdn_params)

        images = torch.randn(1, 1, 28, 28)
        repeats = 6 if patch_size >= 4 else 3
        gdn_metrics = benchmark_forward(gdn, images, device, repeats=repeats)
        vit_metrics = benchmark_forward(vit, images, device, repeats=repeats)

        entry = {
            "patch_size": patch_size,
            "sequence_length": (28 // patch_size) ** 2,
            "gdn": {
                "params": gdn_params,
                **gdn_metrics,
            },
            "vit": {
                **vit_meta,
                **vit_metrics,
            },
        }
        results["benchmarks"].append(entry)
        print(entry)

    output_path = artifact_dir / "benchmark.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
