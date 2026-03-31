from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spring2026_algorithms.gdn.engine import evaluate_fashion_gdn
from spring2026_algorithms.utils.common import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained Fashion-MNIST GDN checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "gdn_fashion_main.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint override.",
    )
    args = parser.parse_args()
    config = load_yaml(args.config)
    evaluate_fashion_gdn(config, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
