"""Async HTTP client for the IconGen FastAPI service.

All network calls to the generation service go through this module.
Configure the API base URL via the ICONGEN_API_BASE environment variable.
"""
import os
from typing import Any, Dict, List, Optional

import httpx

API_BASE = os.environ.get("ICONGEN_API_BASE", "http://127.0.0.1:8000")
DEFAULT_TIMEOUT = 180.0  # SD inference can take ~30s; give plenty of headroom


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
    payload: Dict[str, Any] = {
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
