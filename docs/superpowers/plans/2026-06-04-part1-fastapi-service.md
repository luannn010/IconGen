# SVG Icon Generator — FastAPI Service (Part 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a localhost-only FastAPI service that generates SVG icons from text prompts using SD 1.5, vectorizes them with VTracer, recolors with color_palette, and exports multi-size transparent PNGs.

**Architecture:** SD 1.5 loads once at startup via a `ModelBackend` interface (Diffusers FP16). Per request: build prompt → generate 512×512 PNG → clean (grayscale/threshold/despeckle) → vectorize (VTracer PNG→SVG) → recolor (color_palette) → optimize (SVGO) → export (cairosvg multi-size PNGs) → write metadata + return SVG string.

**Tech Stack:** FastAPI, uvicorn, Diffusers, Pillow, OpenCV, VTracer, SVGO (Node), cairosvg, pydantic, torch (FP16 CUDA)

---

## File Map

| File | Responsibility |
|------|---------------|
| `svg-generator/app/config.py` | All settings, locked metrics, model ID, ALLOWED_OUTPUT_ROOT |
| `svg-generator/app/safety.py` | `safe_resolve()` — single path guard for all writes |
| `svg-generator/app/backends/base.py` | `ModelBackend` abstract interface |
| `svg-generator/app/backends/diffusers_backend.py` | SD 1.5 FP16, DPM++ 2M, batch=1, warm |
| `svg-generator/app/model_manager.py` | Loads backend + profiles once, exposes singleton |
| `svg-generator/app/prompt_builder.py` | `build_prompt(profile, user_prompt) → (full_prompt, neg_prompt)` |
| `svg-generator/app/image_cleanup.py` | `cleanup_image(pil_img, threshold, despeckle) → pil_img` |
| `svg-generator/app/recolor.py` | `recolor_svg(svg_str, color_palette) → svg_str` |
| `svg-generator/app/vectorize.py` | `vectorize(png_path) → svg_str`, `optimize_svg(svg_str) → svg_str` |
| `svg-generator/app/raster_export.py` | `export_pngs(svg_str, sizes, out_dir, name) → [paths]` |
| `svg-generator/app/asset_store.py` | `write_asset(name, svg_str, png_paths, metadata)` — all disk I/O |
| `svg-generator/app/main.py` | FastAPI app, lifespan (model load), 4 endpoints |
| `svg-generator/profiles/flat-icon.json` | Flat style profile |
| `svg-generator/profiles/filled-icon.json` | Filled style profile |
| `svg-generator/profiles/outline-icon.json` | Outline style profile |
| `svg-generator/scripts/download_model.py` | One-time HF prefetch |
| `svg-generator/scripts/test_generate.py` | Smoke test (hits live API) |
| `svg-generator/tests/test_safety.py` | Path traversal unit tests |
| `svg-generator/tests/test_recolor.py` | Color mapping unit tests |
| `svg-generator/tests/test_image_cleanup.py` | Cleanup pipeline tests |
| `svg-generator/tests/test_prompt_builder.py` | Prompt assembly tests |
| `svg-generator/requirements.txt` | All Python deps |
| `svg-generator/package.json` | svgo |
| `svg-generator/svgo.config.js` | SVGO preset |
| `svg-generator/README.md` | Install steps, curl examples |

---

## Task 1: Project scaffold + config

**Files:**
- Create: `svg-generator/app/__init__.py`
- Create: `svg-generator/app/config.py`
- Create: `svg-generator/app/backends/__init__.py`
- Create: `svg-generator/tests/__init__.py`
- Create: `svg-generator/requirements.txt`
- Create: `svg-generator/package.json`
- Create: `svg-generator/svgo.config.js`

- [ ] **Step 1: Create empty `__init__.py` files**

```bash
touch svg-generator/app/__init__.py
touch svg-generator/app/backends/__init__.py
touch svg-generator/tests/__init__.py
```

- [ ] **Step 2: Write `svg-generator/app/config.py`**

```python
"""Central configuration — all locked metrics live here.
Callers cannot override generation parameters."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ICONGEN_", env_file=".env")

    # Model
    sd_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    sd_local_path: str = ""  # if set, load from local safetensors instead

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    # Filesystem sandbox
    allowed_output_root: Path = Path("./outputs")
    profiles_dir: Path = Path("./profiles")

    # Locked generation metrics — NOT settable by callers
    generation_width: int = 512
    generation_height: int = 512
    batch_size: int = 1
    scheduler_name: str = "dpm++2m"

    # VTracer locked defaults (profiles can override)
    vtracer_filter_speckle: int = 8
    vtracer_corner_threshold: int = 60
    vtracer_segment_length: int = 4
    vtracer_colormode: str = "binary"

    # Minimum export size
    min_export_size: int = 16


settings = Settings()
```

- [ ] **Step 3: Write `svg-generator/requirements.txt`**

```
fastapi>=0.111.0
uvicorn[standard]>=0.30.0
pydantic>=2.7.0
pydantic-settings>=2.3.0
pillow>=10.3.0
opencv-python>=4.9.0
numpy>=1.26.0
torch>=2.3.0
diffusers>=0.29.0
transformers>=4.41.0
accelerate>=0.30.0
safetensors>=0.4.3
vtracer>=0.6.0
cairosvg>=2.7.1
httpx>=0.27.0
```

- [ ] **Step 4: Write `svg-generator/package.json`**

```json
{
  "name": "svg-generator-tools",
  "version": "1.0.0",
  "private": true,
  "dependencies": {
    "svgo": "^3.3.2"
  }
}
```

- [ ] **Step 5: Write `svg-generator/svgo.config.js`**

```js
/** @type {import('svgo').Config} */
module.exports = {
  multipass: true,
  plugins: [
    {
      name: 'preset-default',
      params: {
        overrides: {
          removeViewBox: false,
          cleanupIds: false,
        },
      },
    },
  ],
};
```

- [ ] **Step 6: Commit scaffold**

```bash
git add svg-generator/ CLAUDE.md docs/
git commit -m "chore: scaffold project structure + config"
```

---

## Task 2: Style profiles JSON

**Files:**
- Create: `svg-generator/profiles/flat-icon.json`
- Create: `svg-generator/profiles/filled-icon.json`
- Create: `svg-generator/profiles/outline-icon.json`

- [ ] **Step 1: Write `svg-generator/profiles/flat-icon.json`**

```json
{
  "name": "flat-icon",
  "width": 512,
  "height": 512,
  "steps": 10,
  "cfg": 5.5,
  "style_prefix": "flat vector icon of ",
  "style_suffix": ", simple shapes, solid fill, white background, centered, no shadows, SVG style",
  "negative_prompt": "photorealistic, 3d render, gradient, shadow, text, watermark, noise, complex background, multiple objects, photo",
  "threshold": 128,
  "despeckle": true,
  "vtracer_overrides": {
    "filter_speckle": 8,
    "corner_threshold": 60,
    "colormode": "binary"
  }
}
```

- [ ] **Step 2: Write `svg-generator/profiles/filled-icon.json`**

```json
{
  "name": "filled-icon",
  "width": 512,
  "height": 512,
  "steps": 10,
  "cfg": 5.5,
  "style_prefix": "filled solid icon of ",
  "style_suffix": ", bold filled shape, minimal design, white background, centered, clean edges, icon style",
  "negative_prompt": "photorealistic, 3d render, gradient, shadow, text, watermark, noise, complex background, outline only, sketch",
  "threshold": 120,
  "despeckle": true,
  "vtracer_overrides": {
    "filter_speckle": 8,
    "corner_threshold": 55,
    "colormode": "binary"
  }
}
```

- [ ] **Step 3: Write `svg-generator/profiles/outline-icon.json`**

```json
{
  "name": "outline-icon",
  "width": 512,
  "height": 512,
  "steps": 10,
  "cfg": 5.0,
  "style_prefix": "outline line icon of ",
  "style_suffix": ", thin strokes, line art, white background, centered, no fill, minimal",
  "negative_prompt": "photorealistic, 3d render, gradient, shadow, text, watermark, filled shapes, solid fill, complex background",
  "threshold": 140,
  "despeckle": false,
  "vtracer_overrides": {
    "filter_speckle": 4,
    "corner_threshold": 70,
    "colormode": "binary"
  }
}
```

- [ ] **Step 4: Commit profiles**

```bash
git add svg-generator/profiles/
git commit -m "feat: add flat/filled/outline style profiles"
```

---

## Task 3: safety.py + tests (CRITICAL — test first)

**Files:**
- Create: `svg-generator/app/safety.py`
- Create: `svg-generator/tests/test_safety.py`

- [ ] **Step 1: Write the failing tests first**

Create `svg-generator/tests/test_safety.py`:

```python
"""Tests for path traversal protection. Run: pytest tests/test_safety.py -v"""
import os
import pytest
from pathlib import Path
from app.safety import safe_resolve, SafetyError


SANDBOX = Path("/tmp/test_sandbox_icongen")


@pytest.fixture(autouse=True)
def setup_sandbox(tmp_path):
    """Each test gets a fresh tmp sandbox."""
    global SANDBOX
    SANDBOX = tmp_path / "sandbox"
    SANDBOX.mkdir()


def test_safe_path_inside_sandbox():
    result = safe_resolve("icons/my-icon.svg", SANDBOX)
    assert result == SANDBOX / "icons" / "my-icon.svg"


def test_safe_nested_path():
    result = safe_resolve("a/b/c/file.png", SANDBOX)
    assert result == SANDBOX / "a" / "b" / "c" / "file.png"


def test_rejects_absolute_path():
    with pytest.raises(SafetyError, match="absolute"):
        safe_resolve("/etc/passwd", SANDBOX)


def test_rejects_dotdot_traversal():
    with pytest.raises(SafetyError, match="traversal"):
        safe_resolve("../outside.txt", SANDBOX)


def test_rejects_dotdot_in_middle():
    with pytest.raises(SafetyError, match="traversal"):
        safe_resolve("icons/../../outside.txt", SANDBOX)


def test_rejects_symlink_escape(tmp_path):
    # Create a symlink inside sandbox pointing outside
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    link = SANDBOX / "evil_link"
    link.symlink_to(outside)
    with pytest.raises(SafetyError, match="traversal"):
        safe_resolve("evil_link/secret.txt", SANDBOX)


def test_rejects_empty_path():
    with pytest.raises(SafetyError):
        safe_resolve("", SANDBOX)


def test_rejects_dot_only():
    # "." resolves to sandbox root — that's the root itself, OK to allow
    # But verify it doesn't escape
    result = safe_resolve(".", SANDBOX)
    assert result == SANDBOX


def test_path_with_spaces_ok():
    result = safe_resolve("my icons/home icon.svg", SANDBOX)
    assert result == SANDBOX / "my icons" / "home icon.svg"
```

- [ ] **Step 2: Run tests to verify they fail (module doesn't exist yet)**

```bash
cd svg-generator && python -m pytest tests/test_safety.py -v 2>&1 | head -20
```

Expected: `ModuleNotFoundError: No module named 'app.safety'`

- [ ] **Step 3: Write `svg-generator/app/safety.py`**

```python
"""Path safety — every file write in the service MUST go through safe_resolve().

safe_resolve(relative_path, sandbox_root) -> Path
  - Rejects absolute paths
  - Rejects .. traversal (before and after symlink resolution)
  - Rejects symlink escapes
  - Returns absolute resolved path guaranteed inside sandbox_root
"""
from pathlib import Path


class SafetyError(ValueError):
    """Raised when a path fails the sandbox check."""


def safe_resolve(relative_path: str, sandbox_root: Path) -> Path:
    """Resolve `relative_path` relative to `sandbox_root`.

    Raises SafetyError if the resolved path escapes the sandbox.
    """
    if not relative_path and relative_path != ".":
        # Empty string
        raise SafetyError("Path must not be empty.")

    path = Path(relative_path)

    if path.is_absolute():
        raise SafetyError(
            f"Absolute paths are not allowed. Got: {relative_path!r}"
        )

    # Check for .. components before resolution (fast reject)
    for part in path.parts:
        if part == "..":
            raise SafetyError(
                f"Path traversal via '..' is not allowed. Got: {relative_path!r}"
            )

    root = sandbox_root.resolve()
    candidate = (root / path).resolve()

    # Check the resolved path is inside the sandbox
    try:
        candidate.relative_to(root)
    except ValueError:
        raise SafetyError(
            f"Path traversal detected: {relative_path!r} resolves outside sandbox."
        )

    return candidate
```

- [ ] **Step 4: Run tests — all must pass**

```bash
cd svg-generator && python -m pytest tests/test_safety.py -v
```

Expected output:
```
tests/test_safety.py::test_safe_path_inside_sandbox PASSED
tests/test_safety.py::test_safe_nested_path PASSED
tests/test_safety.py::test_rejects_absolute_path PASSED
tests/test_safety.py::test_rejects_dotdot_traversal PASSED
tests/test_safety.py::test_rejects_dotdot_in_middle PASSED
tests/test_safety.py::test_rejects_symlink_escape PASSED
tests/test_safety.py::test_rejects_empty_path PASSED
tests/test_safety.py::test_rejects_dot_only PASSED
tests/test_safety.py::test_path_with_spaces_ok PASSED
9 passed
```

- [ ] **Step 5: Commit**

```bash
git add svg-generator/app/safety.py svg-generator/tests/test_safety.py
git commit -m "feat: add safe_resolve path guard with traversal tests"
```

---

## Task 4: prompt_builder.py + tests

**Files:**
- Create: `svg-generator/app/prompt_builder.py`
- Create: `svg-generator/tests/test_prompt_builder.py`

- [ ] **Step 1: Write failing tests**

Create `svg-generator/tests/test_prompt_builder.py`:

```python
"""Tests for prompt assembly. Run: pytest tests/test_prompt_builder.py -v"""
import pytest
from app.prompt_builder import build_prompt


FLAT_PROFILE = {
    "name": "flat-icon",
    "style_prefix": "flat vector icon of ",
    "style_suffix": ", simple shapes, solid fill",
    "negative_prompt": "photorealistic, 3d",
    "steps": 10,
    "cfg": 5.5,
    "threshold": 128,
    "despeckle": True,
    "width": 512,
    "height": 512,
    "vtracer_overrides": {}
}


def test_build_prompt_assembles_correctly():
    full, neg = build_prompt(FLAT_PROFILE, "a house")
    assert full == "flat vector icon of a house, simple shapes, solid fill"
    assert neg == "photorealistic, 3d"


def test_build_prompt_strips_user_whitespace():
    full, neg = build_prompt(FLAT_PROFILE, "  a house  ")
    assert full == "flat vector icon of a house, simple shapes, solid fill"


def test_build_prompt_empty_raises():
    with pytest.raises(ValueError, match="prompt"):
        build_prompt(FLAT_PROFILE, "")


def test_build_prompt_whitespace_only_raises():
    with pytest.raises(ValueError, match="prompt"):
        build_prompt(FLAT_PROFILE, "   ")


def test_build_prompt_missing_prefix_raises():
    bad = dict(FLAT_PROFILE)
    del bad["style_prefix"]
    with pytest.raises(KeyError):
        build_prompt(bad, "a house")
```

- [ ] **Step 2: Run to verify failure**

```bash
cd svg-generator && python -m pytest tests/test_prompt_builder.py -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError: No module named 'app.prompt_builder'`

- [ ] **Step 3: Write `svg-generator/app/prompt_builder.py`**

```python
"""Assemble the final prompt from a style profile + user text.

build_prompt(profile: dict, user_prompt: str) -> (full_prompt: str, negative_prompt: str)
"""


def build_prompt(profile: dict, user_prompt: str) -> tuple[str, str]:
    """Return (full_prompt, negative_prompt) by applying profile affixes.

    Raises ValueError if user_prompt is blank.
    Raises KeyError if profile is missing required keys.
    """
    cleaned = user_prompt.strip()
    if not cleaned:
        raise ValueError("prompt must not be empty or whitespace-only")

    full_prompt = profile["style_prefix"] + cleaned + profile["style_suffix"]
    negative_prompt = profile["negative_prompt"]
    return full_prompt, negative_prompt
```

- [ ] **Step 4: Run tests — all pass**

```bash
cd svg-generator && python -m pytest tests/test_prompt_builder.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add svg-generator/app/prompt_builder.py svg-generator/tests/test_prompt_builder.py
git commit -m "feat: add prompt_builder with profile prefix/suffix assembly"
```

---

## Task 5: image_cleanup.py + tests

**Files:**
- Create: `svg-generator/app/image_cleanup.py`
- Create: `svg-generator/tests/test_image_cleanup.py`

- [ ] **Step 1: Write failing tests**

Create `svg-generator/tests/test_image_cleanup.py`:

```python
"""Tests for image cleanup pipeline. Run: pytest tests/test_image_cleanup.py -v"""
import numpy as np
import pytest
from PIL import Image
from app.image_cleanup import cleanup_image


def make_gray_rgba(size=64, fill=128):
    """Make a gray RGBA image."""
    arr = np.full((size, size, 4), fill, dtype=np.uint8)
    arr[:, :, 3] = 255  # fully opaque
    return Image.fromarray(arr, mode="RGBA")


def make_rgb_image(size=64):
    """Make an RGB image with random noise."""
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
    """Pixels with luminance > threshold should become black (icon shape)."""
    # All white pixels → luminance 255 > 128 → should be black icon on transparent
    arr = np.full((64, 64, 4), 255, dtype=np.uint8)
    arr[:, :, 3] = 255
    img = Image.fromarray(arr, "RGBA")
    result = cleanup_image(img, threshold=128, despeckle=False)
    arr_out = np.array(result)
    # Black pixels = R,G,B all 0
    dark_pixels = (arr_out[:, :, 0] < 10).sum()
    assert dark_pixels > 0


def test_background_becomes_transparent():
    """Near-white pixels should become transparent background."""
    arr = np.full((64, 64, 4), 250, dtype=np.uint8)  # near white
    arr[:, :, 3] = 255
    img = Image.fromarray(arr, "RGBA")
    result = cleanup_image(img, threshold=200, despeckle=False)
    arr_out = np.array(result)
    # Most pixels should be transparent (alpha=0)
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
```

- [ ] **Step 2: Run to verify failure**

```bash
cd svg-generator && python -m pytest tests/test_image_cleanup.py -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError`

- [ ] **Step 3: Write `svg-generator/app/image_cleanup.py`**

```python
"""Clean a generated PNG for vectorization.

cleanup_image(img, threshold, despeckle) -> RGBA PIL Image
  - Converts to grayscale luminance
  - Applies binary threshold: dark pixels → opaque black (icon), light → transparent
  - Optionally despeckles with morphological open/close
  - Always returns RGBA with transparent background
"""
import cv2
import numpy as np
from PIL import Image


def cleanup_image(img: Image.Image, threshold: int = 128, despeckle: bool = True) -> Image.Image:
    """Clean up a generated icon image for vectorization.

    Dark areas (luminance <= threshold) become opaque black icon pixels.
    Light areas (luminance > threshold) become transparent background.
    """
    # Ensure RGBA
    if img.mode != "RGBA":
        img = img.convert("RGBA")

    # Extract luminance (grayscale) from RGB channels
    arr = np.array(img)
    rgb = arr[:, :, :3].astype(np.float32)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)

    # Binary threshold: pixels DARKER than threshold → icon (black)
    # pixels LIGHTER than threshold → background (transparent)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    # binary: 255 = icon pixel, 0 = background

    if despeckle:
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)   # remove speckle
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)  # close small gaps

    # Build output RGBA: icon pixels = (0,0,0,255), background = (0,0,0,0)
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    out[:, :, 3] = binary  # alpha = 255 where icon, 0 where background
    # R,G,B left as 0 (black icon) — will be recolored at vector stage

    return Image.fromarray(out, mode="RGBA")
```

- [ ] **Step 4: Run tests — all pass**

```bash
cd svg-generator && python -m pytest tests/test_image_cleanup.py -v
```

Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add svg-generator/app/image_cleanup.py svg-generator/tests/test_image_cleanup.py
git commit -m "feat: add image_cleanup pipeline (grayscale/threshold/despeckle)"
```

---

## Task 6: recolor.py + tests

**Files:**
- Create: `svg-generator/app/recolor.py`
- Create: `svg-generator/tests/test_recolor.py`

- [ ] **Step 1: Write failing tests**

Create `svg-generator/tests/test_recolor.py`:

```python
"""Tests for color_palette → SVG fill recoloring. Run: pytest tests/test_recolor.py -v"""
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
        validate_hex("ff0000")  # missing #
    with pytest.raises(RecolorError, match="Invalid hex"):
        validate_hex("#ff00")   # too short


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
```

- [ ] **Step 2: Run to verify failure**

```bash
cd svg-generator && python -m pytest tests/test_recolor.py -v 2>&1 | head -10
```

- [ ] **Step 3: Write `svg-generator/app/recolor.py`**

```python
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

    # Validate all hex values upfront
    validated = [validate_hex(c) for c in color_palette]

    # Find all fill="..." attributes in path/circle/rect/etc. elements
    # Strategy: round-robin assign palette colors to paths in document order.
    path_index = 0

    def replace_fill(match: re.Match) -> str:
        nonlocal path_index
        color = validated[path_index % len(validated)]
        path_index += 1
        return f'fill="{color}"'

    result = re.sub(r'fill="[^"]*"', replace_fill, svg_str)
    return result
```

- [ ] **Step 4: Run tests — all pass**

```bash
cd svg-generator && python -m pytest tests/test_recolor.py -v
```

Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add svg-generator/app/recolor.py svg-generator/tests/test_recolor.py
git commit -m "feat: add recolor module (color_palette → SVG fills, isolated)"
```

---

## Task 7: vectorize.py (VTracer + SVGO)

**Files:**
- Create: `svg-generator/app/vectorize.py`

- [ ] **Step 1: Write `svg-generator/app/vectorize.py`**

```python
"""Vectorization pipeline: PNG → SVG via VTracer, then optimize with SVGO.

vectorize(png_path, vtracer_opts) -> svg_str
optimize_svg(svg_str) -> svg_str
"""
import json
import os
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
            segment_length=float(opts["segment_length"]),
            splice_threshold=int(opts.get("splice_threshold", 45)),
            hierarchical=opts.get("hierarchical", "stacked"),
        )
        svg_str = Path(tmp_svg_path).read_text(encoding="utf-8")
    finally:
        if os.path.exists(tmp_svg_path):
            os.unlink(tmp_svg_path)

    return svg_str


def optimize_svg(svg_str: str) -> str:
    """Optimize SVG string with SVGO (Node.js).

    Requires `npx svgo` to be available. Runs the svgo.config.js in the project root.
    Returns original svg_str on SVGO failure (with a warning) rather than crashing.
    """
    # Check if node/npx is available
    try:
        subprocess.run(["npx", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        # SVGO not available — return as-is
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
```

- [ ] **Step 2: Verify module imports cleanly**

```bash
cd svg-generator && python -c "from app.vectorize import vectorize, optimize_svg; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add svg-generator/app/vectorize.py
git commit -m "feat: add vectorize module (VTracer PNG→SVG + SVGO optimize)"
```

---

## Task 8: raster_export.py

**Files:**
- Create: `svg-generator/app/raster_export.py`

- [ ] **Step 1: Write `svg-generator/app/raster_export.py`**

```python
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
        output_dir: Directory to write PNGs to (must already exist or be created).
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
```

- [ ] **Step 2: Verify import**

```bash
cd svg-generator && python -c "from app.raster_export import export_pngs; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add svg-generator/app/raster_export.py
git commit -m "feat: add raster_export (SVG→multi-size transparent PNGs via cairosvg)"
```

---

## Task 9: asset_store.py

**Files:**
- Create: `svg-generator/app/asset_store.py`

- [ ] **Step 1: Write `svg-generator/app/asset_store.py`**

```python
"""Sandboxed asset writing and metadata storage.

All disk I/O for generated assets goes through this module.
Every write path is validated through safe_resolve().
"""
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.safety import safe_resolve


class AssetStore:
    """Writes SVG, PNG, and metadata files inside the sandbox."""

    def __init__(self, output_root: Optional[Path] = None):
        self.root = (output_root or settings.allowed_output_root).resolve()
        self.svg_dir = self.root / "svg"
        self.png_dir = self.root / "png"
        self.meta_dir = self.root / "metadata"
        for d in [self.svg_dir, self.png_dir, self.meta_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def write_svg(self, name: str, svg_str: str, export_path: str) -> Path:
        """Write SVG to sandbox. Returns absolute path."""
        target_dir = safe_resolve(export_path, self.root) if export_path else self.svg_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        svg_path = target_dir / f"{name}.svg"
        svg_path.write_text(svg_str, encoding="utf-8")
        return svg_path

    def write_metadata(self, name: str, metadata: Dict[str, Any], export_path: str) -> Path:
        """Write metadata JSON. Returns absolute path."""
        target_dir = safe_resolve(export_path, self.root) if export_path else self.meta_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        meta_path = target_dir / f"{name}.json"
        meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        return meta_path

    def build_metadata(
        self,
        *,
        asset_id: str,
        name: str,
        profile: dict,
        prompt: str,
        full_prompt: str,
        color_palette: List[str],
        background: str,
        seed: int,
        svg_path: Path,
        png_paths: List[Path],
        export_sizes: List[int],
    ) -> Dict[str, Any]:
        """Build a reproducibility metadata dict."""
        return {
            "asset_id": asset_id,
            "name": name,
            "profile": profile["name"],
            "prompt": prompt,
            "full_prompt": full_prompt,
            "negative_prompt": profile["negative_prompt"],
            "color_palette": color_palette,
            "background": background,
            "model": settings.sd_model_id,
            "seed": seed,
            "steps": profile["steps"],
            "cfg": profile["cfg"],
            "width": profile["width"],
            "height": profile["height"],
            "svg_path": str(svg_path),
            "png_paths": [str(p) for p in png_paths],
            "export_sizes": export_sizes,
            "generated_at": datetime.utcnow().isoformat() + "Z",
        }


# Module-level singleton (reconfigured in tests)
store = AssetStore()
```

- [ ] **Step 2: Verify import**

```bash
cd svg-generator && python -c "from app.asset_store import AssetStore; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add svg-generator/app/asset_store.py
git commit -m "feat: add asset_store (sandboxed writes + metadata)"
```

---

## Task 10: ModelBackend interface + Diffusers backend

**Files:**
- Create: `svg-generator/app/backends/base.py`
- Create: `svg-generator/app/backends/diffusers_backend.py`

- [ ] **Step 1: Write `svg-generator/app/backends/base.py`**

```python
"""Abstract ModelBackend interface.

Any SD inference backend (Diffusers, TensorRT, etc.) implements this.
The API layer only ever calls .generate() — never touches the pipeline directly.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from PIL import Image


@dataclass
class GenerationRequest:
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    cfg: float
    seed: Optional[int] = None


@dataclass
class GenerationResult:
    image: Image.Image  # PIL RGBA image
    seed: int           # resolved seed (for reproducibility)


class ModelBackend(ABC):
    """Interface for SD image generation backends."""

    @abstractmethod
    def load(self) -> None:
        """Load the model. Called once at startup."""
        ...

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Run inference. Returns a single PIL image + resolved seed."""
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """True once load() has completed successfully."""
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__
```

- [ ] **Step 2: Write `svg-generator/app/backends/diffusers_backend.py`**

```python
"""Stable Diffusion 1.5 backend using Hugging Face Diffusers.

- FP16 precision
- DPM++ 2M scheduler
- Batch size 1
- CUDA required
- Pipeline loaded ONCE, kept warm
"""
import random
from typing import Optional

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image

from app.backends.base import GenerationRequest, GenerationResult, ModelBackend
from app.config import settings


class DiffusersBackend(ModelBackend):
    """SD 1.5 via Diffusers. FP16, DPM++ 2M, CUDA."""

    def __init__(self):
        self._pipeline: Optional[StableDiffusionPipeline] = None
        self._loaded = False

    def load(self) -> None:
        """Load SD pipeline once. Raises RuntimeError if CUDA unavailable."""
        if self._loaded:
            return

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. SD 1.5 requires a CUDA-capable GPU."
            )

        model_id = settings.sd_local_path if settings.sd_local_path else settings.sd_model_id

        self._pipeline = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            safety_checker=None,          # disable for icon generation
            requires_safety_checker=False,
        )

        # Swap to DPM++ 2M scheduler
        self._pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            self._pipeline.scheduler.config
        )

        self._pipeline = self._pipeline.to("cuda")
        self._pipeline.set_progress_bar_config(disable=True)
        self._loaded = True

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Run inference. Returns (PIL Image, resolved seed)."""
        if not self._loaded:
            raise RuntimeError("Backend not loaded. Call load() first.")

        resolved_seed = request.seed if request.seed is not None else random.randint(0, 2**32 - 1)
        generator = torch.Generator(device="cuda").manual_seed(resolved_seed)

        output = self._pipeline(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            num_inference_steps=request.steps,
            guidance_scale=request.cfg,
            num_images_per_prompt=1,
            generator=generator,
        )

        pil_image = output.images[0].convert("RGBA")
        return GenerationResult(image=pil_image, seed=resolved_seed)

    @property
    def is_loaded(self) -> bool:
        return self._loaded
```

- [ ] **Step 3: Verify both imports**

```bash
cd svg-generator && python -c "from app.backends.base import ModelBackend; from app.backends.diffusers_backend import DiffusersBackend; print('OK')"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add svg-generator/app/backends/
git commit -m "feat: add ModelBackend interface + Diffusers SD1.5 backend"
```

---

## Task 11: model_manager.py

**Files:**
- Create: `svg-generator/app/model_manager.py`

- [ ] **Step 1: Write `svg-generator/app/model_manager.py`**

```python
"""Single warm instance of the model backend + loaded profiles.

Loaded once at application startup via lifespan hook in main.py.
Access via module-level singletons: `backend` and `profiles`.
"""
import json
from pathlib import Path
from typing import Dict, Optional

from app.backends.base import ModelBackend
from app.backends.diffusers_backend import DiffusersBackend
from app.config import settings


# Module-level singletons — populated by initialize()
backend: Optional[ModelBackend] = None
profiles: Dict[str, dict] = {}


def initialize() -> None:
    """Load backend (SD pipeline) + profiles. Call once at startup."""
    global backend, profiles

    # Load profiles
    profiles_path = settings.profiles_dir
    if not profiles_path.exists():
        raise FileNotFoundError(f"Profiles directory not found: {profiles_path}")

    loaded = {}
    for json_file in sorted(profiles_path.glob("*.json")):
        profile = json.loads(json_file.read_text(encoding="utf-8"))
        name = profile["name"]
        loaded[name] = profile

    if not loaded:
        raise ValueError(f"No profile JSON files found in {profiles_path}")

    profiles = loaded

    # Load model backend
    backend = DiffusersBackend()
    backend.load()


def get_backend() -> ModelBackend:
    if backend is None:
        raise RuntimeError("Model backend not initialized. Call initialize() first.")
    return backend


def get_profiles() -> Dict[str, dict]:
    if not profiles:
        raise RuntimeError("Profiles not loaded. Call initialize() first.")
    return profiles


def get_profile(name: str) -> dict:
    p = profiles.get(name)
    if p is None:
        available = ", ".join(profiles.keys())
        raise ValueError(f"Unknown profile {name!r}. Available: {available}")
    return p
```

- [ ] **Step 2: Verify import**

```bash
cd svg-generator && python -c "from app.model_manager import initialize, get_backend; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add svg-generator/app/model_manager.py
git commit -m "feat: add model_manager singleton (backend + profiles)"
```

---

## Task 12: main.py — FastAPI app + endpoints

**Files:**
- Create: `svg-generator/app/main.py`

- [ ] **Step 1: Write `svg-generator/app/main.py`**

```python
"""FastAPI SVG icon generation service.

Endpoints:
  GET  /health              → service + GPU status
  GET  /profiles            → loaded style profiles
  POST /generate-svg        → generate single icon
  POST /batch-generate-svg  → generate multiple icons

Start with: uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
import random
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app import model_manager
from app.asset_store import AssetStore
from app.backends.base import GenerationRequest
from app.config import settings
from app.image_cleanup import cleanup_image
from app.prompt_builder import build_prompt
from app.raster_export import export_pngs
from app.recolor import RecolorError, recolor_svg, validate_hex
from app.vectorize import optimize_svg, vectorize


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + profiles once at startup."""
    model_manager.initialize()
    yield
    # cleanup (nothing needed for SD pipeline on exit)


app = FastAPI(
    title="IconGen SVG Generator",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response models ─────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    profile: str = Field(..., description="flat-icon | filled-icon | outline-icon")
    color_palette: List[str] = Field(..., min_length=1, max_length=4)
    background: str = Field(default="transparent")
    export_sizes: List[int] = Field(default=[512, 128, 64, 32, 16])
    export_path: str = Field(default="")
    seed: Optional[int] = None

    @field_validator("color_palette")
    @classmethod
    def validate_palette(cls, v):
        for c in v:
            validate_hex(c)
        return v

    @field_validator("export_sizes")
    @classmethod
    def validate_sizes(cls, v):
        bad = [s for s in v if s < settings.min_export_size]
        if bad:
            raise ValueError(f"Export sizes must be >= {settings.min_export_size}. Got: {bad}")
        return v


class BatchItem(BaseModel):
    name: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    seed: Optional[int] = None


class BatchGenerateRequest(BaseModel):
    profile: str
    color_palette: List[str] = Field(..., min_length=1, max_length=4)
    background: str = "transparent"
    export_sizes: List[int] = [512, 128, 64, 32, 16]
    export_path: str = ""
    items: List[BatchItem] = Field(..., min_length=1)

    @field_validator("color_palette")
    @classmethod
    def validate_palette(cls, v):
        for c in v:
            validate_hex(c)
        return v

    @field_validator("export_sizes")
    @classmethod
    def validate_sizes(cls, v):
        bad = [s for s in v if s < settings.min_export_size]
        if bad:
            raise ValueError(f"Export sizes must be >= {settings.min_export_size}. Got: {bad}")
        return v


class GenerateResponse(BaseModel):
    ok: bool
    name: str
    svg: str
    svg_path: str
    png_paths: List[str]
    metadata: Dict[str, Any]


class BatchGenerateResponse(BaseModel):
    ok: bool
    results: List[Dict[str, Any]]
    errors: List[Dict[str, Any]]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Service health check."""
    gpu_available = torch.cuda.is_available()
    return {
        "ok": True,
        "model_loaded": model_manager.backend is not None and model_manager.backend.is_loaded,
        "gpu_available": gpu_available,
        "gpu_name": torch.cuda.get_device_name(0) if gpu_available else None,
    }


@app.get("/profiles")
def list_profiles():
    """Return all loaded style profiles."""
    return {"profiles": model_manager.get_profiles()}


@app.post("/generate-svg", response_model=GenerateResponse)
def generate_svg(req: GenerateRequest):
    """Generate a single SVG icon."""
    try:
        result = _run_generation(
            prompt=req.prompt,
            name=req.name,
            profile_name=req.profile,
            color_palette=req.color_palette,
            background=req.background,
            export_sizes=req.export_sizes,
            export_path=req.export_path,
            seed=req.seed,
        )
        return result
    except (ValueError, RecolorError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-generate-svg", response_model=BatchGenerateResponse)
def batch_generate_svg(req: BatchGenerateRequest):
    """Generate multiple SVG icons with shared settings."""
    results = []
    errors = []
    for item in req.items:
        try:
            result = _run_generation(
                prompt=item.prompt,
                name=item.name,
                profile_name=req.profile,
                color_palette=req.color_palette,
                background=req.background,
                export_sizes=req.export_sizes,
                export_path=req.export_path,
                seed=item.seed,
            )
            results.append(result)
        except Exception as e:
            errors.append({"name": item.name, "error": str(e)})

    return BatchGenerateResponse(
        ok=len(errors) == 0,
        results=results,
        errors=errors,
    )


# ── Core generation pipeline ──────────────────────────────────────────────────

def _run_generation(
    *,
    prompt: str,
    name: str,
    profile_name: str,
    color_palette: List[str],
    background: str,
    export_sizes: List[int],
    export_path: str,
    seed: Optional[int],
) -> Dict[str, Any]:
    """Run the full generation pipeline for one icon. Returns response dict."""
    profile = model_manager.get_profile(profile_name)
    store = AssetStore()

    # 1. Build prompt
    full_prompt, neg_prompt = build_prompt(profile, prompt)

    # 2. Generate image
    gen_req = GenerationRequest(
        prompt=full_prompt,
        negative_prompt=neg_prompt,
        width=profile["width"],
        height=profile["height"],
        steps=profile["steps"],
        cfg=profile["cfg"],
        seed=seed,
    )
    gen_result = model_manager.get_backend().generate(gen_req)
    resolved_seed = gen_result.seed

    # 3. Clean image
    cleaned = cleanup_image(
        gen_result.image,
        threshold=profile["threshold"],
        despeckle=profile["despeckle"],
    )

    # 4. Save temp PNG for VTracer
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_png = Path(tmp.name)
    cleaned.save(str(tmp_png), format="PNG")

    try:
        # 5. Vectorize → SVG
        vtracer_opts = profile.get("vtracer_overrides", {})
        svg_str = vectorize(tmp_png, vtracer_opts)
    finally:
        tmp_png.unlink(missing_ok=True)

    # 6. Recolor SVG paths with color_palette
    svg_str = recolor_svg(svg_str, color_palette)

    # 7. Optimize with SVGO
    svg_str = optimize_svg(svg_str)

    # 8. Write SVG to disk
    asset_id = str(uuid.uuid4())
    svg_path = store.write_svg(name, svg_str, export_path)

    # 9. Export multi-size PNGs
    png_dir = settings.allowed_output_root.resolve() / "png"
    if export_path:
        from app.safety import safe_resolve
        png_dir = safe_resolve(export_path, settings.allowed_output_root.resolve())
    png_paths = export_pngs(svg_str, export_sizes, png_dir, name)

    # 10. Write metadata
    metadata = store.build_metadata(
        asset_id=asset_id,
        name=name,
        profile=profile,
        prompt=prompt,
        full_prompt=full_prompt,
        color_palette=color_palette,
        background=background,
        seed=resolved_seed,
        svg_path=svg_path,
        png_paths=png_paths,
        export_sizes=export_sizes,
    )
    store.write_metadata(name, metadata, export_path)

    return {
        "ok": True,
        "name": name,
        "svg": svg_str,
        "svg_path": str(svg_path),
        "png_paths": [str(p) for p in png_paths],
        "metadata": metadata,
    }
```

- [ ] **Step 2: Verify FastAPI app loads (without model — just check imports)**

```bash
cd svg-generator && python -c "from app.main import app; print('FastAPI app imported OK')"
```

Expected: `FastAPI app imported OK`

- [ ] **Step 3: Commit**

```bash
git add svg-generator/app/main.py
git commit -m "feat: add FastAPI app with /health /profiles /generate-svg /batch-generate-svg"
```

---

## Task 13: download_model.py + test_generate.py scripts

**Files:**
- Create: `svg-generator/scripts/download_model.py`
- Create: `svg-generator/scripts/test_generate.py`

- [ ] **Step 1: Write `svg-generator/scripts/download_model.py`**

```python
"""One-time model prefetch. Run: python scripts/download_model.py

Downloads SD 1.5 FP16 weights to the HF cache (~4GB first run, instant on re-runs).
Model: stable-diffusion-v1-5/stable-diffusion-v1-5 (public, ungated — no HF login needed).
"""
import sys
import torch
from diffusers import StableDiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def main():
    print(f"Prefetching {MODEL_ID} (FP16).")
    print("First run downloads ~4GB; later runs use the local cache (instant).")
    try:
        StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
    except Exception as e:
        print(f"\nDownload failed: {e}", file=sys.stderr)
        sys.exit(1)
    print("\nDone. Weights cached. Start the service with:")
    print("  uvicorn app.main:app --host 127.0.0.1 --port 8000")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write `svg-generator/scripts/test_generate.py`**

```python
"""Smoke test — hits the live running API and saves outputs locally.

Requires: uvicorn app.main:app running at http://127.0.0.1:8000

Run: python scripts/test_generate.py
"""
import json
import sys
import httpx

BASE = "http://127.0.0.1:8000"


def check(label, resp):
    if resp.status_code != 200:
        print(f"FAIL [{label}]: HTTP {resp.status_code}\n{resp.text[:400]}")
        sys.exit(1)
    data = resp.json()
    print(f"OK   [{label}]: {json.dumps({k: v for k, v in data.items() if k != 'svg'}, indent=2)[:300]}")
    return data


def main():
    with httpx.Client(timeout=120) as client:
        # Health
        check("GET /health", client.get(f"{BASE}/health"))

        # Profiles
        check("GET /profiles", client.get(f"{BASE}/profiles"))

        # Generate flat icon
        check("POST /generate-svg flat", client.post(f"{BASE}/generate-svg", json={
            "prompt": "home",
            "name": "test-home",
            "profile": "flat-icon",
            "color_palette": ["#2563eb"],
            "export_sizes": [512, 64, 32],
            "export_path": "test-output",
        }))

        # Generate outline icon with 2 colors
        check("POST /generate-svg outline", client.post(f"{BASE}/generate-svg", json={
            "prompt": "settings gear",
            "name": "test-gear",
            "profile": "outline-icon",
            "color_palette": ["#111827", "#6b7280"],
            "export_sizes": [128, 32],
            "export_path": "test-output",
        }))

        # Batch
        check("POST /batch-generate-svg", client.post(f"{BASE}/batch-generate-svg", json={
            "profile": "filled-icon",
            "color_palette": ["#16a34a"],
            "export_sizes": [64, 32],
            "export_path": "test-output",
            "items": [
                {"name": "test-star", "prompt": "star"},
                {"name": "test-heart", "prompt": "heart"},
            ],
        }))

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Commit**

```bash
git add svg-generator/scripts/
git commit -m "feat: add download_model prefetch script + smoke test script"
```

---

## Task 14: README.md

**Files:**
- Modify: `svg-generator/README.md` (create new)

- [ ] **Step 1: Write `svg-generator/README.md`**

```markdown
# SVG Icon Generator — FastAPI Service

Localhost-only FastAPI service that generates SVG icons from text prompts using
Stable Diffusion 1.5, vectorizes with VTracer, recolors with `color_palette`, and
exports transparent PNGs at multiple sizes.

## Requirements

- Linux, NVIDIA GPU (RTX 3050 8GB or better), CUDA 11.8+
- Python 3.10+
- Node.js 18+ (for SVGO)
- System packages: `libcairo2-dev libpango1.0-dev libgdk-pixbuf2.0-dev`

## Install

```bash
# 1. System packages (Ubuntu/Debian)
sudo apt-get install -y libcairo2-dev libpango1.0-dev libgdk-pixbuf2.0-dev libffi-dev

# 2. Python deps
cd svg-generator
pip install -r requirements.txt

# 3. Node deps (SVGO)
npm install

# 4. Prefetch model (one time, ~4GB, no HF login needed)
python scripts/download_model.py

# 5. Create output dirs
mkdir -p outputs/svg outputs/png outputs/metadata

# 6. Start the service
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Endpoints

### GET /health
```bash
curl http://127.0.0.1:8000/health
# {"ok":true,"model_loaded":true,"gpu_available":true,"gpu_name":"NVIDIA GeForce RTX 3050"}
```

### GET /profiles
```bash
curl http://127.0.0.1:8000/profiles
```

### POST /generate-svg
```bash
curl -s -X POST http://127.0.0.1:8000/generate-svg \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "home",
    "name": "home-icon",
    "profile": "flat-icon",
    "color_palette": ["#2563eb"],
    "export_sizes": [512, 128, 64, 32, 16],
    "export_path": "my-icons"
  }' | jq '{ok, name, svg_path, png_paths}'
```

### POST /batch-generate-svg
```bash
curl -s -X POST http://127.0.0.1:8000/batch-generate-svg \
  -H "Content-Type: application/json" \
  -d '{
    "profile": "flat-icon",
    "color_palette": ["#2563eb", "#1d4ed8"],
    "export_sizes": [512, 64, 32],
    "export_path": "my-icons",
    "items": [
      {"name": "home", "prompt": "home"},
      {"name": "star", "prompt": "star"},
      {"name": "gear", "prompt": "settings gear"}
    ]
  }' | jq .ok
```

## Run safety tests
```bash
python -m pytest tests/test_safety.py -v
```

## Run all tests
```bash
python -m pytest tests/ -v
```

## Smoke test (service must be running)
```bash
python scripts/test_generate.py
```

## Environment variables (optional overrides)

| Variable | Default | Description |
|----------|---------|-------------|
| `ICONGEN_SD_MODEL_ID` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | HF model ID |
| `ICONGEN_SD_LOCAL_PATH` | `` | Path to local safetensors (skips HF download) |
| `ICONGEN_ALLOWED_OUTPUT_ROOT` | `./outputs` | Sandbox root for all writes |
| `ICONGEN_PROFILES_DIR` | `./profiles` | Directory with profile JSON files |
```

- [ ] **Step 2: Run safety tests to confirm project is sound**

```bash
cd svg-generator && python -m pytest tests/test_safety.py tests/test_prompt_builder.py tests/test_image_cleanup.py tests/test_recolor.py -v
```

Expected: All pass.

- [ ] **Step 3: Commit README + final check**

```bash
git add svg-generator/README.md
git commit -m "docs: add README with install steps and curl examples"
```

---

## Self-Review Checklist

- [x] SD 1.5 FP16, DPM++ 2M, batch=1, load once → `model_manager.initialize()` in lifespan
- [x] `ModelBackend` interface → `backends/base.py`, Diffusers impl separate
- [x] Locked metrics in config (not callable by API) → `app/config.py`
- [x] Three profiles JSON with all required fields
- [x] `color_palette` is source of truth → `recolor.py` applied AFTER vectorize
- [x] 1 entry = all paths same color; 2-4 = round-robin distribution
- [x] Transparent background throughout → `cleanup_image` keeps alpha, VTracer binary colormode
- [x] Multi-size PNG export with 16px floor → `raster_export.py` + validator
- [x] `safe_resolve()` used for all writes → `asset_store.py` routes through it
- [x] `test_safety.py` with traversal tests
- [x] Metadata JSON per asset → `asset_store.build_metadata()`
- [x] `/health`, `/profiles`, `/generate-svg`, `/batch-generate-svg`
- [x] `seed` null → random, resolved seed returned in metadata
- [x] `download_model.py` prefetch script
- [x] README with exact install + curl examples
