"""Tests for image cleanup pipeline. Run: cd svg-generator && pytest tests/test_image_cleanup.py -v"""
import numpy as np
import pytest
from PIL import Image
from app.image_cleanup import cleanup_image, mask_to_trace_image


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


def make_wood_clapperboard(size=90):
    """Reproduces the real SD failure: a 3-luminance-level image.

    - border-connected MID-tone COLORED background (brown 'wood', lum ~81)
    - a dark frame block (lum ~20)
    - a LIGHT interior enclosed by the frame (lum ~235)

    A single luminance threshold (Otsu) lumps the brown background in with the
    dark frame (both darker than the light interior) and floods the whole canvas
    to opaque. Only background-color removal from the border fixes it.
    """
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = 120, 70, 40  # brown wood background
    arr[:, :, 3] = 255
    o = size // 5
    arr[o:-o, o:-o, :3] = 20      # dark frame block
    i = size // 3
    arr[i:-i, i:-i, :3] = 235     # near-white enclosed interior
    return Image.fromarray(arr, mode="RGBA")


def test_colored_dark_background_is_removed():
    """Regression: a dark COLORED background must not flood the whole canvas opaque.

    Base SD 1.5 puts icons on textured/colored backgrounds (e.g. wood grain). A pure
    luminance threshold treated the entire frame as subject, producing a solid block.
    Background-color removal from the border must leave only the centered subject.
    """
    img = make_wood_clapperboard(90)
    result = cleanup_image(img, threshold=160, despeckle=False)
    arr = np.array(result)

    opaque_frac = (arr[:, :, 3] == 255).mean()
    assert opaque_frac < 0.5, f"Colored background not removed; opaque_frac={opaque_frac:.2f}"

    corners = [arr[0, 0, 3], arr[0, -1, 3], arr[-1, 0, 3], arr[-1, -1, 3]]
    assert all(c == 0 for c in corners), f"Background corners should be transparent, got {corners}"

    # Centre of the subject must remain opaque
    mid = 90 // 2
    assert arr[mid, mid, 3] == 255, "Subject centre should be opaque"


def test_mask_to_trace_image_renders_black_on_white_rgb():
    """The cleaned alpha-mask must be rendered as black-shape-on-white RGB for VTracer.

    VTracer's binary colormode traces RGB and ignores alpha. The cleaned mask is black
    everywhere in RGB (shape encoded only in alpha), so VTracer would trace one solid
    block. This helper makes the shape black on a white background so VTracer traces it.
    """
    arr = np.zeros((20, 20, 4), dtype=np.uint8)
    arr[5:15, 5:15, 3] = 255  # opaque square in the centre, transparent elsewhere
    img = Image.fromarray(arr, mode="RGBA")

    out = mask_to_trace_image(img)

    assert out.mode == "RGB"
    o = np.array(out)
    assert tuple(o[10, 10]) == (0, 0, 0), "opaque subject pixel should be black"
    assert tuple(o[0, 0]) == (255, 255, 255), "transparent background pixel should be white"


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
