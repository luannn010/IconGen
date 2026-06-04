"""Apply color_palette to SVG path fills.

color_palette is THE source of truth for colors:
  1 entry  → paint ALL paths that single color
  2-4 entries → distribute paths across palette by index (round-robin)

This module is intentionally isolated for easy tuning of color mapping logic.
"""
import re
from typing import List


class RecolorError(ValueError):
    pass


_HEX_RE = re.compile(r'^#[0-9a-fA-F]{6}$')


def validate_hex(color: str) -> str:
    """Validate and return a hex color string. Raises RecolorError if invalid."""
    if not _HEX_RE.match(color):
        raise RecolorError(f"Invalid hex color: {color!r}. Expected format: #rrggbb")
    return color


def recolor_svg(svg_str: str, color_palette: List[str]) -> str:
    """Replace fill colors in SVG paths using color_palette.

    Args:
        svg_str: The SVG XML string (from VTracer output).
        color_palette: 1-4 hex color strings (#rrggbb). Source of truth for colors.

    Returns:
        SVG string with updated fill attributes.

    Raises:
        RecolorError: If palette is empty, has >4 entries, or contains invalid hex.
    """
    if not color_palette:
        raise RecolorError("color_palette must have 1-4 entries, got 0.")
    if len(color_palette) > 4:
        raise RecolorError(
            f"color_palette must have 1-4 entries, got {len(color_palette)}."
        )

    validated = [validate_hex(c) for c in color_palette]

    # Remove VTracer background rectangle (full-canvas rect with fill — not part of the icon)
    # VTracer binary mode outputs <rect width="100%" height="100%" fill="#ffffff"/> or similar.
    # Removing it preserves the transparent background.
    svg_str = re.sub(r'<rect\b[^/]*/>', '', svg_str)

    path_index = 0

    def replace_fill(match: re.Match) -> str:
        nonlocal path_index
        color = validated[path_index % len(validated)]
        path_index += 1
        return f'fill="{color}"'

    result = re.sub(r'fill="[^"]*"', replace_fill, svg_str)
    return result
