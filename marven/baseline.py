"""Use the Nuremberg trainer on MarVen's two-class cache."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "nuremberg-9/experiments/05_model_comparison"


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"", "1", "2", "3"}:
        sys.exit("Set CUDA_VISIBLE_DEVICES to one of 1, 2, 3, or to an empty string for CPU.")
    sys.path.insert(0, str(REFERENCE))
    import train_baseline

    train_baseline.SCRIBES = (1, 2)
    train_baseline.main()
