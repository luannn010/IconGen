"""Tests for image cleanup pipeline. Run: cd svg-generator && pytest tests/test_image_cleanup.py -v"""
import numpy as np
import pytest
from PIL import Image
from app.image_cleanup import cleanup_image


def make_gray_rgba(size=64, fill=128):
    arr = np.full((size, size, 4), fill, dtype=np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def make_rgb_image(size=64):
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_returns_rgba():
    img = make_gray_rgba()
    result = cleanup_image(img, threshold=128, despeckle=False)
    assert result.mode == "RGBA"


def test_rgb_input_converted_to_rgba():
    img = make_rgb_image()
    result = cleanup_image(img, threshold=128, despeckle=False)
    assert result.mode == "RGBA"


def test_above_threshold_becomes_black():
    """Pixels with luminance > threshold should become black icon pixels."""
    arr = np.full((64, 64, 4), 255, dtype=np.uint8)
    arr[:, :, 3] = 255
    img = Image.fromarray(arr, "RGBA")
    result = cleanup_image(img, threshold=128, despeckle=False)
    arr_out = np.array(result)
    dark_pixels = (arr_out[:, :, 0] < 10).sum()
    assert dark_pixels > 0


def test_background_becomes_transparent():
    arr = np.full((64, 64, 4), 250, dtype=np.uint8)
    arr[:, :, 3] = 255
    img = Image.fromarray(arr, "RGBA")
    result = cleanup_image(img, threshold=200, despeckle=False)
    arr_out = np.array(result)
    transparent = (arr_out[:, :, 3] == 0).sum()
    total = 64 * 64
    assert transparent > total * 0.8


def test_size_preserved():
    img = make_gray_rgba(size=128)
    result = cleanup_image(img, threshold=128, despeckle=False)
    assert result.size == (128, 128)


def test_despeckle_runs_without_error():
    img = make_gray_rgba(size=64)
    result = cleanup_image(img, threshold=128, despeckle=True)
    assert result.mode == "RGBA"
