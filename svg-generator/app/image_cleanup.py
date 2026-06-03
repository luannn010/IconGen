"""Clean a generated PNG for vectorization.

cleanup_image(img, threshold, despeckle) -> RGBA PIL Image
  - Converts to grayscale luminance
  - Applies binary threshold: dark pixels -> opaque black (icon), light -> transparent
  - Optionally despeckles with morphological open/close
  - Always returns RGBA with transparent background
"""
import cv2
import numpy as np
from PIL import Image


def cleanup_image(img: Image.Image, threshold: int = 128, despeckle: bool = True) -> Image.Image:
    """Clean up a generated icon image for vectorization.

    Dark areas (luminance <= threshold) become opaque black icon pixels.
    Light areas (luminance > threshold) become transparent background.
    """
    if img.mode != "RGBA":
        img = img.convert("RGBA")

    arr = np.array(img)
    rgb = arr[:, :, :3].astype(np.float32)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)

    # THRESH_BINARY_INV: pixels DARKER than threshold -> 255 (icon), lighter -> 0 (background)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    if despeckle:
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Output RGBA: icon pixels = (0,0,0,255), background = (0,0,0,0)
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    out[:, :, 3] = binary  # alpha channel

    return Image.fromarray(out, mode="RGBA")
