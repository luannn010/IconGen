"""Vectorization pipeline: PNG → SVG via VTracer, tidy, then optionally optimize.

vectorize(png_path, vtracer_opts) -> svg_str   # VTracer + tidy_svg (self-contained)
tidy_svg(svg_str, precision) -> svg_str        # viewBox + precision + transform cleanup
optimize_svg(svg_str) -> svg_str               # optional extra pass via SVGO (Node)
"""
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import vtracer


def vectorize(png_path: Path, vtracer_opts: Optional[dict] = None) -> str:
    """Convert a cleaned PNG to SVG using VTracer.

    Args:
        png_path: Path to the cleaned PNG (RGBA, transparent background).
        vtracer_opts: Dict of VTracer option overrides. Falls back to locked defaults.

    Returns:
        SVG string.

    Raises:
        FileNotFoundError: if png_path does not exist.
        RuntimeError: if VTracer fails.
    """
    if not png_path.exists():
        raise FileNotFoundError(f"PNG not found: {png_path}")

    opts = {
        "colormode": "binary",
        "filter_speckle": 8,
        "corner_threshold": 60,
        "segment_length": 4.0,
        "splice_threshold": 45,
        "hierarchical": "stacked",
    }
    if vtracer_opts:
        opts.update(vtracer_opts)

    with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as tmp_svg:
        tmp_svg_path = tmp_svg.name

    try:
        vtracer.convert_image_to_svg_py(
            str(png_path),
            tmp_svg_path,
            colormode=opts["colormode"],
            filter_speckle=int(opts["filter_speckle"]),
            corner_threshold=int(opts["corner_threshold"]),
            length_threshold=float(opts["segment_length"]),
            splice_threshold=int(opts.get("splice_threshold", 45)),
            hierarchical=opts.get("hierarchical", "stacked"),
        )
        svg_str = Path(tmp_svg_path).read_text(encoding="utf-8")
    finally:
        if os.path.exists(tmp_svg_path):
            os.unlink(tmp_svg_path)

    # Make the SVG scalable + compact without depending on Node/SVGO.
    return tidy_svg(svg_str)


# Matches a decimal number (must contain a dot) so we only round floats, not ints.
_FLOAT_RE = re.compile(r"-?\d+\.\d+")
_SVG_TAG_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_NOOP_TRANSFORM_RE = re.compile(r'\s*transform="translate\(\s*0\s*[ ,]\s*0\s*\)"')
_WIDTH_RE = re.compile(r'width="(\d+(?:\.\d+)?)"')
_HEIGHT_RE = re.compile(r'height="(\d+(?:\.\d+)?)"')


def tidy_svg(svg_str: str, precision: int = 2) -> str:
    """Make a VTracer SVG scalable and compact — no external tools required.

    1. Round all floating-point coordinates to `precision` decimals (VTracer emits
       ~16 decimals, which bloats the file enormously).
    2. Strip no-op ``transform="translate(0,0)"`` attributes.
    3. Inject ``viewBox="0 0 W H"`` from the width/height if it is missing, so the
       icon scales to any size instead of being locked to its pixel dimensions.
    """
    # 1. Round coordinate precision.
    def _round(match: re.Match) -> str:
        value = round(float(match.group(0)), precision)
        if value == int(value):
            return str(int(value))
        return f"{value:.{precision}f}".rstrip("0").rstrip(".")

    svg_str = _FLOAT_RE.sub(_round, svg_str)

    # 2. Remove no-op translate transforms.
    svg_str = _NOOP_TRANSFORM_RE.sub("", svg_str)

    # 3. Ensure a viewBox on the <svg> element.
    tag_match = _SVG_TAG_RE.search(svg_str)
    if tag_match:
        svg_tag = tag_match.group(0)
        if "viewBox" not in svg_tag:
            wm = _WIDTH_RE.search(svg_tag)
            hm = _HEIGHT_RE.search(svg_tag)
            if wm and hm:
                w = int(float(wm.group(1)))
                h = int(float(hm.group(1)))
                new_tag = svg_tag[:-1] + f' viewBox="0 0 {w} {h}">'
                svg_str = svg_str.replace(svg_tag, new_tag, 1)

    return svg_str


def optimize_svg(svg_str: str) -> str:
    """Optimize SVG string with SVGO (Node.js).

    Requires `npx svgo` to be available (Node.js + npm install in svg-generator/).
    Returns original svg_str on SVGO failure (with a warning) rather than crashing.
    """
    try:
        subprocess.run(["npx", "--version"], capture_output=True, check=True, timeout=10)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        import warnings
        warnings.warn(
            "SVGO (npx) not found — SVG optimization skipped. "
            "Install Node.js and run 'npm install' in the svg-generator/ directory."
        )
        return svg_str

    with (
        tempfile.NamedTemporaryFile(suffix=".svg", mode="w", delete=False, encoding="utf-8") as in_f,
        tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as out_f,
    ):
        in_f.write(svg_str)
        in_path = in_f.name
        out_path = out_f.name

    try:
        result = subprocess.run(
            ["npx", "svgo", "--input", in_path, "--output", out_path],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(Path(__file__).parent.parent),  # svg-generator/ dir where package.json lives
        )
        if result.returncode == 0:
            return Path(out_path).read_text(encoding="utf-8")
        else:
            import warnings
            warnings.warn(f"SVGO exited {result.returncode}: {result.stderr[:200]}")
            return svg_str
    except subprocess.TimeoutExpired:
        import warnings
        warnings.warn("SVGO timed out — skipping optimization")
        return svg_str
    finally:
        for p in [in_path, out_path]:
            if os.path.exists(p):
                os.unlink(p)
