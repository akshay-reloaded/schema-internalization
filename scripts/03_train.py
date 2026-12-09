"""Run mlx_lm's LoRA trainer under a hard MLX memory ceiling.

mlx_lm's `lora` CLI has no memory-limit flag, and MLX's own default lets a run
allocate 1.5x the GPU's recommended working set -- enough, on a 24 GB machine,
to push macOS into swap and freeze the UI. This wrapper installs the cap (see
harnessft.memcap) before importing anything that allocates, then hands off to
mlx_lm.lora.main() with argv untouched, so every flag and the YAML config
behave exactly as they do under `python -m mlx_lm lora`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harnessft import memcap

memcap.apply()

from mlx_lm.lora import main  # noqa: E402  (must follow the cap)

if __name__ == "__main__":
    try:
        main()
    finally:
        memcap.report_peak("train")
