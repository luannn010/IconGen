"""Render the master SVG to multiple transparent PNGs.

export_pngs(svg_str, sizes, output_dir, name) -> List[Path]
  - Uses cairosvg to render the SVG at each requested pixel size
  - All output PNGs have transparent backgrounds
  - Sizes below 16 are rejected (enforced at API layer too)
  - Returns list of written paths
"""
from pathlib import Path
from typing import List


def export_pngs(
    svg_str: str,
    sizes: List[int],
    output_dir: Path,
    name: str,
) -> List[Path]:
    """Render SVG to transparent PNGs at each requested size.

    Args:
        svg_str: Optimized SVG string (master asset).
        sizes: List of pixel sizes (width=height, square). All must be >= 16.
        output_dir: Directory to write PNGs to (created if it doesn't exist).
        name: Base filename (without extension or size suffix).

    Returns:
        List of absolute Paths to written PNG files.

    Raises:
        ImportError: If cairosvg is not installed.
        ValueError: If any size < 16.
    """
    try:
        import cairosvg
    except ImportError:
        raise ImportError(
            "cairosvg is required for PNG export. Install with: pip install cairosvg"
        )

    invalid = [s for s in sizes if s < 16]
    if invalid:
        raise ValueError(f"Export sizes must be >= 16px. Got: {invalid}")

    output_dir.mkdir(parents=True, exist_ok=True)
    svg_bytes = svg_str.encode("utf-8")
    written: List[Path] = []

    for size in sizes:
        out_path = output_dir / f"{name}-{size}x{size}.png"
        cairosvg.svg2png(
            bytestring=svg_bytes,
            write_to=str(out_path),
            output_width=size,
            output_height=size,
        )
        written.append(out_path)

    return written
