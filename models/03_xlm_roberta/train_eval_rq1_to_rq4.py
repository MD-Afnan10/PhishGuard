"""Model 03: XLM-RoBERTa-base fine-tuned & evaluated across RQ1-RQ4."""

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
        model_key="03_xlm_roberta",
        model_description="Fine-tuned xlm-roberta-base (FP16, class-weighted, val FPR-guarded threshold).",
        pretrained_dir=ROOT / "models" / "_pretrained_cache" / "xlm-roberta-base",
        model_root_dir=HERE,
        lr=3e-5,
        batch_size=16,
        grad_accum=2,
        max_length=128,
    )


if __name__ == "__main__":
    main()
