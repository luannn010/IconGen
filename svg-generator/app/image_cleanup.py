"""Clean a generated PNG for vectorization.

cleanup_image(img, threshold, despeckle, bg_tolerance, min_component_frac) -> RGBA PIL Image

Strategy
--------
Base SD 1.5 frequently places the icon on a TEXTURED or COLORED background (e.g.
wood grain, gradients) instead of plain white — even when the prompt says
"white background". A pure luminance threshold then can't separate a dark subject
from a dark background and floods the whole canvas to opaque.

So the primary method is **border-color background removal**: flood-fill inward
from the image border, matching the background colour within a tolerance. Whatever
is NOT reachable from the border (the centred subject) is kept. This is robust to
any solid-ish background colour.

If the flood-fill classifies almost the entire image as background (a near-uniform
image, or the subject colour happens to match the border), we fall back to the
older luminance-threshold method so we never return an empty icon.

Always returns RGBA with a transparent background.
"""
import cv2
import numpy as np
from PIL import Image


def cleanup_image(
    img: Image.Image,
    threshold: int = 128,
    despeckle: bool = True,
    bg_tolerance: int = 32,
    min_component_frac: float = 0.002,
) -> Image.Image:
    """Clean up a generated icon image for vectorization.

    Args:
        img: Source image (any mode).
        threshold: Fallback luminance threshold (used only when border removal is
            not applicable to a near-uniform image).
        despeckle: Apply morphological open/close to remove noise and smooth edges.
        bg_tolerance: Per-channel colour tolerance for the border flood-fill. Higher
            values remove more of a textured/varied background.
        min_component_frac: Drop connected subject components smaller than this
            fraction of the image (removes stray speckles and thin seams).

    Returns:
        RGBA image: subject pixels opaque black (0,0,0,255), background transparent.
    """
    if img.mode != "RGBA":
        img = img.convert("RGBA")

    arr = np.array(img)
    rgb = np.ascontiguousarray(arr[:, :, :3])
    h, w = rgb.shape[:2]

    # 1. Remove the background by colour, reaching inward from the border.
    background = _flood_fill_background(rgb, bg_tolerance)

    # 2. Near-uniform image, or subject colour ≈ border colour → flood-fill is no
    #    help. Fall back to luminance thresholding so we don't return an empty icon.
    if background.mean() > 0.97:
        return _threshold_cleanup(rgb, threshold, despeckle, h, w)

    # 3. Subject = everything the border flood-fill did NOT reach.
    subject = np.where(~background, 255, 0).astype(np.uint8)

    # 4. Smooth + despeckle, then keep only sizeable connected components.
    if despeckle:
        k = np.ones((5, 5), np.uint8)
        subject = cv2.morphologyEx(subject, cv2.MORPH_OPEN, k)
        subject = cv2.morphologyEx(subject, cv2.MORPH_CLOSE, k)
    subject = _keep_large_components(subject, min_component_frac)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, 3] = subject
    return Image.fromarray(out, mode="RGBA")


def mask_to_trace_image(rgba: Image.Image) -> Image.Image:
    """Render a cleaned alpha-mask RGBA image as a black-shape-on-white RGB image.

    VTracer's binary colormode traces the RGB channels and IGNORES alpha. The cleaned
    mask encodes the shape purely in alpha (its RGB is uniformly black), so VTracer
    would see a solid black canvas and emit a single full-canvas path. Rendering the
    shape as black on a white background lets VTracer trace the actual shape; the white
    background is not emitted as a path, so the final SVG stays transparent.
    """
    arr = np.array(rgba.convert("RGBA"))
    alpha = arr[:, :, 3]
    rgb = np.full((arr.shape[0], arr.shape[1], 3), 255, dtype=np.uint8)
    rgb[alpha > 127] = (0, 0, 0)
    return Image.fromarray(rgb, mode="RGB")


def _flood_fill_background(rgb: np.ndarray, tol: int) -> np.ndarray:
    """Return a boolean mask, True where a pixel is border-connected background.

    Seeds the flood-fill from the four corners and the midpoints of each edge so a
    background that varies across the image is still fully captured.
    """
    h, w = rgb.shape[:2]
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    flood = rgb.copy()
    seeds = [
        (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
        (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2),
    ]
    lo = (tol, tol, tol)
    hi = (tol, tol, tol)
    for sx, sy in seeds:
        cv2.floodFill(
            flood, ff_mask, (sx, sy), 0,
            loDiff=lo, upDiff=hi,
            flags=4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY,
        )
    return ff_mask[1:-1, 1:-1] > 0


def _keep_large_components(mask: np.ndarray, min_frac: float) -> np.ndarray:
    """Zero out connected components smaller than `min_frac` of the image area."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(1, int(min_frac * mask.size))
    out = np.zeros_like(mask)
    for i in range(1, n):  # label 0 is the mask's own background
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def _threshold_cleanup(
    rgb: np.ndarray, threshold: int, despeckle: bool, h: int, w: int
) -> Image.Image:
    """Fallback: luminance normalise + Otsu threshold (dark = subject)."""
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)
    gray_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    otsu_val, binary_otsu = cv2.threshold(
        gray_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    if 20 <= otsu_val <= 235:
        binary = binary_otsu
    else:
        _, binary = cv2.threshold(gray_norm, threshold, 255, cv2.THRESH_BINARY_INV)

    if despeckle:
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, 3] = binary
    return Image.fromarray(out, mode="RGBA")
