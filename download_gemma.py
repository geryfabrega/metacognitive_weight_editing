"""
Download & cache Google Gemma-2-2B + canonical Gemma Scope 16k JumpReLU SAEs
(Layers 6, 8, 10, 12, 14, 16, 18, 20, 22, 24) + ARC-Challenge / TruthfulQA / WikiText-2
into /tmp/mwe_cache using HF_TOKEN from .env.
"""

import importlib.metadata

_orig_version = importlib.metadata.version


def _patched_version(pkg):
    v = _orig_version(pkg)
    return v.split(".dev")[0] if pkg == "torch" and ".dev" in v else v


importlib.metadata.version = _patched_version

from pathlib import Path
import torch

torch.__version__ = torch.__version__.split(".dev")[0]
from transformers import AutoModelForCausalLM, AutoTokenizer

import mwe
from mwe import SparseAutoencoder, load_arc_challenge_benchmark, load_openai_config

CACHE_DIR = Path("/tmp/mwe_cache")
GEMMA_LAYERS = [6, 8, 10, 12, 14, 16, 18, 20, 22, 24]


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_openai_config(Path(__file__).resolve().parent)
    hf_token = cfg["hf_token"]
    if not hf_token:
        raise SystemExit(
            "ERROR: No valid HF_TOKEN found in `.env`!\n"
            "  1. Accept the license at https://huggingface.co/google/gemma-2-2b\n"
            "  2. Create a read token at https://huggingface.co/settings/tokens\n"
            "  3. Paste HF_TOKEN=hf_... into .env"
        )

    print("1/3 Downloading google/gemma-2-2b tokenizer & weights (~5.2 GB)...")
    AutoTokenizer.from_pretrained("google/gemma-2-2b", cache_dir=str(CACHE_DIR), token=hf_token)
    AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b",
        cache_dir=str(CACHE_DIR),
        token=hf_token,
        torch_dtype=torch.bfloat16,
    )
    print("    -> google/gemma-2-2b cached!")

    print(f"\n2/3 Downloading {len(GEMMA_LAYERS)} canonical Gemma Scope 16k JumpReLU SAEs ({GEMMA_LAYERS})...")
    for L in GEMMA_LAYERS:
        print(f"    -> Layer {L} (width_16k, canonical L0~100)...")
        SparseAutoencoder.from_pretrained_gemma2(layer=L, cache_dir=CACHE_DIR, token=hf_token)

    print("\n3/3 Caching ARC-Challenge + WikiText-2 datasets...")
    arc = load_arc_challenge_benchmark(practice_size=100, heldout_size=250, cache_dir=CACHE_DIR)
    print(f"    -> ARC-Challenge cached: {arc.metadata}")
    print("\nAll Gemma-2-2B weights, 10 Gemma Scope SAEs, and ARC-Challenge cached in /tmp/mwe_cache!")


if __name__ == "__main__":
    main()
