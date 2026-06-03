"""MCP server exposing SVG icon generation as LLM-callable tools.

Tools:
  generate_svg_icon        — generate a single SVG icon
  batch_generate_svg_icons — generate multiple SVG icons with shared settings

Prerequisites: FastAPI service must be running at ICONGEN_API_BASE
(default: http://127.0.0.1:8000).

Run:
  cd svg-generator
  python -m icongen_mcp.server
"""
import pathlib
import re
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP

from .client import batch_generate_svg, generate_svg

# ── MCP server instance ────────────────────────────────────────────────────────

mcp = FastMCP(
    name="icongen",
    instructions=(
        "SVG icon generation tools powered by Stable Diffusion + VTracer vectorization.\n\n"
        "IMPORTANT: `color_palette` is the SOURCE OF TRUTH for icon colors. "
        "The prompt may mention colors to guide composition, but the actual SVG "
        "fill colors are always set by `color_palette` — always provide it.\n\n"
        "`export_path` must be a relative path (e.g. 'my-icons'). "
        "Absolute paths and '..' traversal are rejected."
    ),
)

# ── Validation helpers ─────────────────────────────────────────────────────────

_HEX_RE = re.compile(r'^#[0-9a-fA-F]{6}$')
_VALID_PROFILES = {"flat-icon", "filled-icon", "outline-icon"}


def _validate_inputs(
    color_palette: list,
    export_sizes: list,
    export_path: str,
    profile: str,
) -> None:
    """Pre-validate inputs before forwarding to the API. Raises ValueError on failure."""
    if profile not in _VALID_PROFILES:
        raise ValueError(
            f"profile must be one of {sorted(_VALID_PROFILES)}. Got: {profile!r}"
        )
    if not (1 <= len(color_palette) <= 4):
        raise ValueError(
            f"color_palette must have 1-4 entries. Got: {len(color_palette)}"
        )
    for c in color_palette:
        if not _HEX_RE.match(c):
            raise ValueError(
                f"Invalid hex color: {c!r}. Expected #rrggbb format (e.g. '#ff0000')."
            )
    bad_sizes = [s for s in export_sizes if s < 16]
    if bad_sizes:
        raise ValueError(
            f"All export_sizes must be >= 16px. Got invalid: {bad_sizes}"
        )
    p = pathlib.Path(export_path)
    if p.is_absolute() or export_path.startswith("/") or export_path.startswith("\\"):
        raise ValueError(
            "export_path must be a relative path, not absolute. "
            f"Got: {export_path!r}"
        )
    for part in p.parts:
        if part == "..":
            raise ValueError(
                "export_path must not contain '..' traversal. "
                f"Got: {export_path!r}"
            )


# ── Tool: generate_svg_icon ────────────────────────────────────────────────────

@mcp.tool(
    description=(
        "Generate a single SVG icon from a text prompt using Stable Diffusion + VTracer.\n\n"
        "Parameters:\n"
        "- prompt: Describe the icon shape (e.g. 'home', 'settings gear', 'shopping cart'). "
        "May mention colors for composition guidance, but color_palette controls actual SVG colors.\n"
        "- name: Filename base for saved assets, no extension (e.g. 'home-icon').\n"
        "- profile: Icon style — 'flat-icon' (solid flat shapes), 'filled-icon' (bold filled), "
        "'outline-icon' (thin strokes/line art).\n"
        "- color_palette: 1-4 hex colors (#rrggbb). SOURCE OF TRUTH for SVG fill colors. "
        "1 entry = all paths that color. 2-4 entries = distributed round-robin across paths.\n"
        "- export_sizes: Pixel sizes to export as PNGs (all must be >= 16). "
        "Default: [512, 128, 64, 32, 16].\n"
        "- export_path: Relative path under the sandbox root for output files "
        "(e.g. 'my-project/icons'). Must be relative — no absolute paths or '..'.\n"
        "- seed: Optional integer seed for reproducibility. Omit for random.\n\n"
        "Returns the SVG string, SVG file path, PNG file paths, and metadata "
        "(including resolved seed for reproducibility)."
    )
)
async def generate_svg_icon(
    prompt: str,
    name: str,
    profile: str,
    color_palette: list[str],
    background: str = "transparent",
    export_sizes: list[int] = [512, 128, 64, 32, 16],
    export_path: str = "",
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate a single SVG icon."""
    _validate_inputs(color_palette, export_sizes, export_path, profile)

    result = await generate_svg(
        prompt=prompt,
        name=name,
        profile=profile,
        color_palette=color_palette,
        background=background,
        export_sizes=export_sizes,
        export_path=export_path,
        seed=seed,
    )

    return {
        "ok": result.get("ok"),
        "name": result.get("name"),
        "svg": result.get("svg"),
        "svg_path": result.get("svg_path"),
        "png_paths": result.get("png_paths", []),
        "seed": result.get("metadata", {}).get("seed"),
        "metadata": result.get("metadata"),
    }


# ── Tool: batch_generate_svg_icons ────────────────────────────────────────────

@mcp.tool(
    description=(
        "Generate multiple SVG icons in one call, all sharing the same profile, "
        "color palette, and export settings.\n\n"
        "Parameters:\n"
        "- profile: Icon style for ALL items — 'flat-icon', 'filled-icon', 'outline-icon'.\n"
        "- color_palette: 1-4 hex colors (#rrggbb). Applied to EVERY icon generated. "
        "SOURCE OF TRUTH for colors.\n"
        "- items: Array of objects, each with 'name' (string, required), "
        "'prompt' (string, required), and optional 'seed' (int).\n"
        "- export_sizes: Pixel sizes for all icons (all >= 16). Default: [512, 128, 64, 32, 16].\n"
        "- export_path: Shared relative output path for all icons.\n\n"
        "Returns per-item results (svg, svg_path, png_paths) and any errors."
    )
)
async def batch_generate_svg_icons(
    profile: str,
    color_palette: list[str],
    items: list[dict],
    background: str = "transparent",
    export_sizes: list[int] = [512, 128, 64, 32, 16],
    export_path: str = "",
) -> dict[str, Any]:
    """Batch generate SVG icons with shared settings."""
    _validate_inputs(color_palette, export_sizes, export_path, profile)

    if not items:
        raise ValueError("items must not be empty.")
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"items[{i}] must be an object with 'name' and 'prompt' keys.")
        if not item.get("name"):
            raise ValueError(f"items[{i}].name is required.")
        if not item.get("prompt"):
            raise ValueError(f"items[{i}].prompt is required.")

    result = await batch_generate_svg(
        profile=profile,
        color_palette=color_palette,
        background=background,
        export_sizes=export_sizes,
        export_path=export_path,
        items=items,
    )

    return {
        "ok": result.get("ok"),
        "results": result.get("results", []),
        "errors": result.get("errors", []),
    }


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run()
