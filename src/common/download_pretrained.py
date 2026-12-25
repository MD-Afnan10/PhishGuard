"""
Cache pretrained transformer weights locally in safetensors format under models/_pretrained_cache/.

Downloads:
  - xlm-roberta-base (Hugging Face Hub, native safetensors)
  - google/muril-base-cased (Hugging Face Hub, official safetensors PR refs/pr/3)

Usage:
  python src/common/download_pretrained.py
"""

from __future__ import annotations

from pathlib import Path

from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = ROOT / "models" / "_pretrained_cache"


def cache_model(repo_id: str, local_name: str, revision: str | None = None) -> None:
    out = CACHE_ROOT / local_name
    if (out / "model.safetensors").exists():
        print(f"[skip] {local_name} already cached at {out.relative_to(ROOT)}")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} (revision={revision or 'main'}) -> {out.relative_to(ROOT)}")
    tok = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
    tok.save_pretrained(out)
    kwargs = {"use_safetensors": True}
    if revision:
        kwargs["revision"] = revision
    mdl = AutoModel.from_pretrained(repo_id, **kwargs)
    mdl.save_pretrained(out)
    print(f"  Saved {local_name} successfully.")


def main() -> None:
    cache_model("xlm-roberta-base", "xlm-roberta-base")
    cache_model("google/muril-base-cased", "muril-base-cased", revision="refs/pr/3")
    print("\nAll pretrained models cached locally.")


if __name__ == "__main__":
    main()
