"""Clean a generated PNG for vectorization.

cleanup_image(img, threshold, despeckle) -> RGBA PIL Image
  - Converts to grayscale luminance
  - Normalizes contrast to the full 0-255 range (SD rarely produces pure white backgrounds)
  - Applies Otsu's automatic threshold: separates icon shapes from background without
    a magic number; falls back to the provided `threshold` if Otsu picks something
    outside a sane range (20-235)
  - Optionally despeckles with morphological open/close
  - Always returns RGBA with transparent background
"""
import cv2
import numpy as np
from PIL import Image


def cleanup_image(img: Image.Image, threshold: int = 128, despeckle: bool = True) -> Image.Image:
    """Clean up a generated icon image for vectorization.

    Dark areas become opaque black icon pixels; light areas become transparent background.

    Steps:
    1. Convert to grayscale luminance.
    2. Stretch contrast to 0-255 (counteracts SD's tendency to produce mid-tone images).
    3. Apply Otsu's automatic binary threshold (THRESH_BINARY_INV):
       - Below threshold  → 255 (opaque black shape pixel)
       - Above threshold  → 0   (transparent background)
       Falls back to the provided `threshold` value if Otsu selects something
       outside the sane range [20, 235].
    4. Optional morphological despeckle (open → close) to remove noise.
    """
    if img.mode != "RGBA":
        img = img.convert("RGBA")

    arr = np.array(img)
    rgb = arr[:, :, :3].astype(np.float32)

    # Weighted luminance (Rec. 601)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)

    # ── Contrast normalisation ──────────────────────────────────────────────
    # Stretch the histogram so the darkest pixel = 0, lightest = 255.
    # This makes the threshold robust regardless of SD's overall brightness.
    gray_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ── Otsu's automatic threshold ──────────────────────────────────────────
    # Otsu finds the value that minimises intra-class variance — perfect for a
    # bimodal histogram (dark shapes + light background).
    otsu_val, binary_otsu = cv2.threshold(
        gray_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if 20 <= otsu_val <= 235:
        binary = binary_otsu
    else:
        # Unusual image (near-uniform) — fall back to the profile's manual threshold
        _, binary = cv2.threshold(gray_norm, threshold, 255, cv2.THRESH_BINARY_INV)

    # ── Optional despeckle ──────────────────────────────────────────────────
    if despeckle:
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Output RGBA: icon pixels = (0, 0, 0, 255), background = (0, 0, 0, 0)
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    out[:, :, 3] = binary

    return Image.fromarray(out, mode="RGBA")
