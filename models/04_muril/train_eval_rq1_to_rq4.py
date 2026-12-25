"""Model 04: google/muril-base-cased (MuRIL) fine-tuned & evaluated across RQ1-RQ4."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.transformer_runner import run_all_rqs


def main():
    run_all_rqs(
        model_key="04_muril",
        model_description="Fine-tuned google/muril-base-cased (South Asian + Bangla + Romanized Banglish/code-mixed transformer, FP16).",
        pretrained_dir=ROOT / "models" / "_pretrained_cache" / "muril-base-cased",
        model_root_dir=HERE,
        lr=3e-5,
        batch_size=16,
        grad_accum=2,
        max_length=128,
    )


if __name__ == "__main__":
    main()
