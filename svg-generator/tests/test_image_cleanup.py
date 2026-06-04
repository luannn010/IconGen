"""Tests for image cleanup pipeline. Run: cd svg-generator && pytest tests/test_image_cleanup.py -v"""
import numpy as np
import pytest
from PIL import Image
from app.image_cleanup import cleanup_image


def make_solid_rgba(size=64, fill=128):
    """Solid gray image."""
    arr = np.full((size, size, 4), fill, dtype=np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def make_rgb_image(size=64):
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def make_icon_image(size=64):
    """White background with a dark square in the center — mimics a real SD icon output."""
    arr = np.full((size, size, 4), 240, dtype=np.uint8)  # near-white background
    arr[:, :, 3] = 255
    # Dark center square (the 'icon' shape)
    pad = size // 4
    arr[pad:-pad, pad:-pad, :3] = 30   # near-black shape
    return Image.fromarray(arr, mode="RGBA")


def test_returns_rgba():
    img = make_solid_rgba()
    result = cleanup_image(img, threshold=128, despeckle=False)
    assert result.mode == "RGBA"


def test_rgb_input_converted_to_rgba():
    img = make_rgb_image()
    result = cleanup_image(img, threshold=128, despeckle=False)
    assert result.mode == "RGBA"


def test_size_preserved():
    img = make_solid_rgba(size=128)
    result = cleanup_image(img, threshold=128, despeckle=False)
    assert result.size == (128, 128)


def test_despeckle_runs_without_error():
    img = make_icon_image(size=64)
    result = cleanup_image(img, threshold=128, despeckle=True)
    assert result.mode == "RGBA"


def test_dark_shape_becomes_opaque():
    """Dark center square should survive as opaque pixels after cleanup."""
    img = make_icon_image(size=64)
    result = cleanup_image(img, threshold=128, despeckle=False)
    arr = np.array(result)
    pad = 64 // 4
    # Center region (the shape) should have opaque pixels
    center_alpha = arr[pad:-pad, pad:-pad, 3]
    assert center_alpha.max() == 255, "Dark shape pixels should be opaque"


def test_light_background_becomes_transparent():
    """Light background should become transparent after cleanup."""
    img = make_icon_image(size=64)
    result = cleanup_image(img, threshold=128, despeckle=False)
    arr = np.array(result)
    # Corners are pure background — should be transparent
    corners = [arr[0, 0, 3], arr[0, -1, 3], arr[-1, 0, 3], arr[-1, -1, 3]]
    assert all(c == 0 for c in corners), f"Background corners should be transparent, got {corners}"


def test_contrast_normalisation_handles_mid_tone_image():
    """A mid-tone image (like SD often generates) should still produce some opaque pixels.

    Without contrast normalisation this would produce all-black output (no shapes detected).
    With normalisation the darkest region becomes the 'shape' and lightest becomes 'background'.
    """
    # Build image where 'background' is mid-gray (180) and 'shape' is darker gray (80)
    # Neither is close to 255 — simulates SD mid-tone output
    arr = np.full((64, 64, 4), 180, dtype=np.uint8)
    arr[:, :, 3] = 255
    pad = 64 // 4
    arr[pad:-pad, pad:-pad, :3] = 80   # darker but not black
    img = Image.fromarray(arr, mode="RGBA")

    result = cleanup_image(img, threshold=128, despeckle=False)
    out = np.array(result)

    opaque = (out[:, :, 3] == 255).sum()
    transparent = (out[:, :, 3] == 0).sum()
    assert opaque > 0, "Should have some opaque shape pixels even with mid-tone input"
    assert transparent > 0, "Should have some transparent background pixels"
