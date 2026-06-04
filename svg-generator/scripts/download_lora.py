"""One-time LoRA prefetch. Run: python scripts/download_lora.py

Downloads a flat/app-icon style LoRA (SD 1.5) into the HuggingFace cache so the
service loads it instantly at startup. Public, auth-free — no HF login needed.

Default LoRA: Icons.Redmond 1.5V (app-icon style), ~27 MB.
  repo:    artificialguybr/icons-redmond-1-5v-app-icons-lora-for-sd-liberteredmond-sd-1-5
  file:    IconsRedmond15V-Icons.safetensors
  trigger: icons

After downloading, enable it by writing these to svg-generator/.env (this script
prints the exact block), then restart the service.
"""
import sys

from huggingface_hub import hf_hub_download

LORA_REPO = "artificialguybr/icons-redmond-1-5v-app-icons-lora-for-sd-liberteredmond-sd-1-5"
LORA_FILE = "IconsRedmond15V-Icons.safetensors"
LORA_TRIGGER = "icons"
LORA_SCALE = "0.8"


def main():
    print(f"Prefetching LoRA: {LORA_REPO}")
    print(f"  file: {LORA_FILE} (~27 MB; later runs use the cache)")
    try:
        path = hf_hub_download(repo_id=LORA_REPO, filename=LORA_FILE)
    except Exception as e:
        print(f"\nDownload failed: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\nDone. Cached at:\n  {path}")
    print("\nTo enable the LoRA, put this in svg-generator/.env then restart the service:\n")
    print(f"ICONGEN_LORA_REPO={LORA_REPO}")
    print(f"ICONGEN_LORA_WEIGHT_NAME={LORA_FILE}")
    print(f"ICONGEN_LORA_SCALE={LORA_SCALE}")
    print(f"ICONGEN_LORA_TRIGGER={LORA_TRIGGER}")


if __name__ == "__main__":
    main()
