"""Tests for color_palette → SVG fill recoloring. Run: cd svg-generator && pytest tests/test_recolor.py -v"""
import re
import pytest
from app.recolor import recolor_svg, validate_hex, RecolorError


SIMPLE_SVG = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <path d="M10 10 L90 10 L90 90 Z" fill="#000000"/>
  <path d="M10 90 L50 10 L90 90 Z" fill="#000000"/>
</svg>'''

ONE_PATH_SVG = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <path d="M10 10 L90 90" fill="#000000"/>
</svg>'''


def test_validate_hex_valid():
    assert validate_hex("#ff0000") == "#ff0000"
    assert validate_hex("#FF0000") == "#FF0000"
    assert validate_hex("#abc123") == "#abc123"


def test_validate_hex_invalid_raises():
    with pytest.raises(RecolorError, match="Invalid hex"):
        validate_hex("red")
    with pytest.raises(RecolorError, match="Invalid hex"):
        validate_hex("#gg0000")
    with pytest.raises(RecolorError, match="Invalid hex"):
        validate_hex("ff0000")
    with pytest.raises(RecolorError, match="Invalid hex"):
        validate_hex("#ff00")


def test_single_color_paints_all_paths():
    result = recolor_svg(SIMPLE_SVG, ["#ff0000"])
    fills = re.findall(r'fill="(#[0-9a-fA-F]{6})"', result)
    assert all(f == "#ff0000" for f in fills)
    assert len(fills) == 2


def test_two_colors_distributes():
    result = recolor_svg(SIMPLE_SVG, ["#ff0000", "#0000ff"])
    fills = re.findall(r'fill="(#[0-9a-fA-F]{6})"', result)
    assert len(fills) == 2
    assert "#ff0000" in fills
    assert "#0000ff" in fills


def test_empty_palette_raises():
    with pytest.raises(RecolorError, match="palette"):
        recolor_svg(SIMPLE_SVG, [])


def test_too_many_colors_raises():
    with pytest.raises(RecolorError, match="palette"):
        recolor_svg(SIMPLE_SVG, ["#ff0000", "#00ff00", "#0000ff", "#ffff00", "#ff00ff"])


def test_single_path_single_color():
    result = recolor_svg(ONE_PATH_SVG, ["#123456"])
    assert 'fill="#123456"' in result


def test_preserves_svg_structure():
    result = recolor_svg(SIMPLE_SVG, ["#ff0000"])
    assert "<svg" in result
    assert "</svg>" in result
    assert 'viewBox="0 0 100 100"' in result


def test_strips_background_rect():
    svg_with_rect = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
<rect width="100%" height="100%" fill="#ffffff"/>
<path d="M10 10 L90 90" fill="#000000"/>
</svg>'''
    result = recolor_svg(svg_with_rect, ["#ff0000"])
    assert '<rect' not in result
    assert 'fill="#ff0000"' in result
