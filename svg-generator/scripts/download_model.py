"""One-time model prefetch. Run: python scripts/download_model.py

Downloads SD 1.5 FP16 weights to the HF cache (~4GB first run, instant on re-runs).
Model: stable-diffusion-v1-5/stable-diffusion-v1-5 (public, ungated — no HF login needed).
"""
import sys
import torch
from diffusers import StableDiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def main():
    print(f"Prefetching {MODEL_ID} (FP16).")
    print("First run downloads ~4GB; later runs use the local cache (instant).")
    try:
        StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
    except Exception as e:
        print(f"\nDownload failed: {e}", file=sys.stderr)
        sys.exit(1)
    print("\nDone. Weights cached. Start the service with:")
    print("  uvicorn app.main:app --host 127.0.0.1 --port 8000")


if __name__ == "__main__":
    main()
