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
        if export_path:
            target_dir = safe_resolve(export_path, self.root)
        else:
            target_dir = self.svg_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        svg_path = target_dir / f"{name}.svg"
        svg_path.write_text(svg_str, encoding="utf-8")
        return svg_path

    def write_metadata(self, name: str, metadata: Dict[str, Any], export_path: str) -> Path:
        """Write metadata JSON. Returns absolute path."""
        if export_path:
            target_dir = safe_resolve(export_path, self.root)
        else:
            target_dir = self.meta_dir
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


# Module-level singleton (reconfigured in tests by passing output_root)
store = AssetStore()
