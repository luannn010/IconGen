# SVG Icon Generator — MCP Server Wrapper (Part 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a thin Python MCP server under `mcp/` that exposes two LLM-callable tools (`generate_svg_icon` and `batch_generate_svg_icons`) forwarding to the Part 1 FastAPI service over localhost HTTP.

**Architecture:** MCP server uses the official `mcp` Python SDK (`mcp[cli]`). It is a thin HTTP client — it does no inference, no file I/O. It validates `export_path` is relative before forwarding, enforces palette hex patterns and size floors in the JSON Schema so the calling LLM gets validation feedback, and returns the SVG string + written paths.

**Prerequisites:** Part 1 service must be running at `http://127.0.0.1:8000`.

**Tech Stack:** Python `mcp[cli]` SDK, `httpx` (async HTTP), pydantic

---

## File Map

| File | Responsibility |
|------|---------------|
| `svg-generator/mcp/__init__.py` | Empty package marker |
| `svg-generator/mcp/client.py` | Async HTTP client wrapper for the FastAPI service |
| `svg-generator/mcp/server.py` | MCP server — two tools with strict JSON Schema |
| `svg-generator/mcp/README.md` | Registration instructions + example tool-call JSON |

---

## Task 1: mcp/client.py — HTTP client wrapper

**Files:**
- Create: `svg-generator/mcp/__init__.py`
- Create: `svg-generator/mcp/client.py`

- [ ] **Step 1: Create `svg-generator/mcp/__init__.py`**

```bash
touch svg-generator/mcp/__init__.py
```

- [ ] **Step 2: Write `svg-generator/mcp/client.py`**

```python
"""Async HTTP client for the IconGen FastAPI service.

All network calls to the generation service go through this module.
"""
import os
from typing import Any, Dict, List, Optional

import httpx

API_BASE = os.environ.get("ICONGEN_API_BASE", "http://127.0.0.1:8000")
DEFAULT_TIMEOUT = 180.0  # SD inference can take ~30s; give plenty of room


async def generate_svg(
    *,
    prompt: str,
    name: str,
    profile: str,
    color_palette: List[str],
    background: str = "transparent",
    export_sizes: List[int],
    export_path: str,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """POST /generate-svg and return the JSON response dict."""
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "name": name,
        "profile": profile,
        "color_palette": color_palette,
        "background": background,
        "export_sizes": export_sizes,
        "export_path": export_path,
    }
    if seed is not None:
        payload["seed"] = seed

    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
        resp = await client.post(f"{API_BASE}/generate-svg", json=payload)
        resp.raise_for_status()
        return resp.json()


async def batch_generate_svg(
    *,
    profile: str,
    color_palette: List[str],
    background: str = "transparent",
    export_sizes: List[int],
    export_path: str,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """POST /batch-generate-svg and return the JSON response dict."""
    payload = {
        "profile": profile,
        "color_palette": color_palette,
        "background": background,
        "export_sizes": export_sizes,
        "export_path": export_path,
        "items": items,
    }

    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
        resp = await client.post(f"{API_BASE}/batch-generate-svg", json=payload)
        resp.raise_for_status()
        return resp.json()
```

- [ ] **Step 3: Verify import**

```bash
cd svg-generator && python -c "from mcp.client import generate_svg, batch_generate_svg; print('OK')"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add svg-generator/mcp/
git commit -m "feat: add mcp/client.py async HTTP wrapper"
```

---

## Task 2: mcp/server.py — MCP server with two tools

**Files:**
- Create: `svg-generator/mcp/server.py`

- [ ] **Step 1: Add `mcp` to requirements (if not already present)**

Add to `svg-generator/requirements.txt`:
```
mcp[cli]>=1.0.0
```

Then:
```bash
cd svg-generator && pip install "mcp[cli]>=1.0.0"
```

- [ ] **Step 2: Write `svg-generator/mcp/server.py`**

```python
"""MCP server exposing SVG icon generation as LLM-callable tools.

Tools:
  generate_svg_icon        — generate a single icon
  batch_generate_svg_icons — generate multiple icons with shared settings

The FastAPI service must be running at ICONGEN_API_BASE (default: http://127.0.0.1:8000).

Run: python -m mcp.server
  or: mcp run mcp/server.py
"""
import re
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcp.client import batch_generate_svg, generate_svg

# ── Server instance ────────────────────────────────────────────────────────────

mcp = FastMCP(
    name="icongen",
    instructions=(
        "SVG icon generation tools. Use these to generate high-quality SVG icons "
        "from text prompts using Stable Diffusion + VTracer vectorization.\n\n"
        "IMPORTANT: color_palette is the SOURCE OF TRUTH for icon colors. "
        "The prompt may mention colors to guide composition, but the actual SVG "
        "fill colors are set by color_palette — always provide it.\n\n"
        "export_path must be a relative path (e.g. 'my-icons'). Absolute paths "
        "and '..' traversal are rejected."
    ),
)

# ── Validation helpers ─────────────────────────────────────────────────────────

_HEX_RE = re.compile(r'^#[0-9a-fA-F]{6}$')


def _validate_inputs(
    color_palette: list,
    export_sizes: list,
    export_path: str,
    profile: str,
) -> None:
    """Raise ValueError for any invalid input before forwarding to API."""
    # Profile
    valid_profiles = {"flat-icon", "filled-icon", "outline-icon"}
    if profile not in valid_profiles:
        raise ValueError(f"profile must be one of {sorted(valid_profiles)}. Got: {profile!r}")

    # Palette
    if not (1 <= len(color_palette) <= 4):
        raise ValueError(f"color_palette must have 1-4 entries. Got: {len(color_palette)}")
    for c in color_palette:
        if not _HEX_RE.match(c):
            raise ValueError(f"Invalid hex color: {c!r}. Expected #rrggbb format.")

    # Sizes
    bad = [s for s in export_sizes if s < 16]
    if bad:
        raise ValueError(f"All export_sizes must be >= 16. Got: {bad}")

    # Path safety (MCP layer rejects; API sandbox is the final guard)
    import pathlib
    if pathlib.Path(export_path).is_absolute():
        raise ValueError("export_path must be a relative path, not absolute.")
    for part in pathlib.Path(export_path).parts:
        if part == "..":
            raise ValueError("export_path must not contain '..' traversal.")


# ── Tool: generate_svg_icon ────────────────────────────────────────────────────

@mcp.tool(
    description=(
        "Generate a single SVG icon from a text prompt.\n\n"
        "- `prompt`: Describe the icon (e.g. 'home', 'settings gear', 'shopping cart'). "
        "You may mention colors for composition guidance, but `color_palette` controls "
        "the actual SVG fill colors.\n"
        "- `name`: Filename base for saved assets (no extension, e.g. 'home-icon').\n"
        "- `profile`: Icon style — 'flat-icon' (solid flat shapes), 'filled-icon' "
        "(bold filled), 'outline-icon' (thin strokes).\n"
        "- `color_palette`: 1-4 hex colors (#rrggbb). SOURCE OF TRUTH for colors. "
        "1 entry = all paths that color. 2-4 = distributed across paths.\n"
        "- `export_sizes`: Pixel sizes to export as PNGs (all >= 16). "
        "Default: [512, 128, 64, 32, 16].\n"
        "- `export_path`: Relative path under the sandbox root to write files. "
        "Must be relative (e.g. 'my-project/icons'). No absolute paths or '..'.\n"
        "- `seed`: Optional integer for reproducibility. Omit for random.\n\n"
        "Returns: SVG string, SVG file path, PNG file paths, metadata."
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
        "colors, and export settings.\n\n"
        "- `profile`: Icon style for all items — 'flat-icon', 'filled-icon', 'outline-icon'.\n"
        "- `color_palette`: 1-4 hex colors (#rrggbb). Applied to every icon generated.\n"
        "- `items`: Array of {name, prompt, seed?} objects — one per icon to generate.\n"
        "- `export_sizes`: Pixel sizes for all icons (all >= 16). Default: [512, 128, 64, 32, 16].\n"
        "- `export_path`: Shared relative path under the sandbox root for all outputs.\n\n"
        "Returns: per-item results (svg, svg_path, png_paths) and any errors."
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
    """Batch generate SVG icons."""
    _validate_inputs(color_palette, export_sizes, export_path, profile)

    # Validate items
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
```

- [ ] **Step 3: Verify import**

```bash
cd svg-generator && python -c "from mcp.server import mcp; print('MCP server imported OK')"
```

Expected: `MCP server imported OK`

- [ ] **Step 4: Commit**

```bash
git add svg-generator/mcp/server.py svg-generator/requirements.txt
git commit -m "feat: add MCP server with generate_svg_icon + batch_generate_svg_icons tools"
```

---

## Task 3: mcp/README.md

**Files:**
- Create: `svg-generator/mcp/README.md`

- [ ] **Step 1: Write `svg-generator/mcp/README.md`**

```markdown
# IconGen MCP Server

MCP server wrapper for the SVG icon generation service. Exposes two tools:
- `generate_svg_icon` — generate one icon
- `batch_generate_svg_icons` — generate multiple icons

## Prerequisites

1. Part 1 FastAPI service must be running:
   ```bash
   cd svg-generator
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

## Install

```bash
cd svg-generator
pip install -r requirements.txt   # includes mcp[cli]
```

## Run the MCP server

```bash
cd svg-generator
python -m mcp.server
# or
mcp run mcp/server.py
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ICONGEN_API_BASE` | `http://127.0.0.1:8000` | URL of the FastAPI service |

## Register in Claude Desktop (claude_desktop_config.json)

```json
{
  "mcpServers": {
    "icongen": {
      "command": "python",
      "args": ["-m", "mcp.server"],
      "cwd": "/absolute/path/to/svg-generator",
      "env": {
        "ICONGEN_API_BASE": "http://127.0.0.1:8000"
      }
    }
  }
}
```

## Register in Claude Code (.claude/mcp.json or settings)

```json
{
  "mcpServers": {
    "icongen": {
      "command": "python",
      "args": ["-m", "mcp.server"],
      "cwd": "/absolute/path/to/svg-generator"
    }
  }
}
```

## Example tool-call JSON (generate_svg_icon)

```json
{
  "tool": "generate_svg_icon",
  "arguments": {
    "prompt": "home",
    "name": "home-icon",
    "profile": "flat-icon",
    "color_palette": ["#2563eb"],
    "export_sizes": [512, 128, 64, 32, 16],
    "export_path": "my-project/icons"
  }
}
```

## Example tool-call JSON (batch_generate_svg_icons)

```json
{
  "tool": "batch_generate_svg_icons",
  "arguments": {
    "profile": "flat-icon",
    "color_palette": ["#2563eb", "#1d4ed8"],
    "export_sizes": [512, 64, 32],
    "export_path": "my-project/icons",
    "items": [
      {"name": "home", "prompt": "home"},
      {"name": "star", "prompt": "star"},
      {"name": "gear", "prompt": "settings gear"},
      {"name": "user", "prompt": "person silhouette"}
    ]
  }
}
```

## Important notes

- `color_palette` is the **source of truth** for SVG fill colors. The prompt may
  describe colors to guide composition, but the actual colors in the output SVG are
  always set by `color_palette`.
- `export_path` must be a **relative** path. Absolute paths and `..` traversal are
  rejected both here and by the API service.
- `seed` is optional. When omitted, a random seed is chosen and returned in metadata
  so you can reproduce the exact result later.
```

- [ ] **Step 2: Commit**

```bash
git add svg-generator/mcp/README.md
git commit -m "docs: add MCP server README with registration and example tool calls"
```

---

## Self-Review Checklist

- [x] Two tools: `generate_svg_icon` and `batch_generate_svg_icons`
- [x] `profile` validated as enum (flat-icon | filled-icon | outline-icon)
- [x] `color_palette` validated: hex pattern, 1-4 entries
- [x] `export_sizes` validated: all >= 16
- [x] `export_path` validated: relative, no absolute, no `..`
- [x] Tool descriptions explain that `color_palette` is source of truth for colors
- [x] API base URL configurable via `ICONGEN_API_BASE` env var
- [x] Returns SVG string + all written paths
- [x] `seed` returned in result for reproducibility
- [x] `mcp/README.md` with registration configs for Claude Desktop + Claude Code
- [x] Example tool-call JSON for both tools
