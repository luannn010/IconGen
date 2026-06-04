"""FastAPI SVG icon generation service.

Endpoints:
  GET  /health              → service + GPU status + idle info
  GET  /profiles            → loaded style profiles
  POST /wake                → explicitly load the model now
  POST /sleep               → explicitly unload the model + free VRAM
  POST /generate-svg        → generate single icon (auto-wakes if asleep)
  POST /batch-generate-svg  → generate multiple icons (auto-wakes if asleep)

Model is NOT loaded at startup. It loads on first generation request (or POST /wake).
It auto-unloads after ICONGEN_IDLE_UNLOAD_SECONDS of inactivity (default 300s; 0 disables).

Start: uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
import asyncio
import logging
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
from app.image_cleanup import cleanup_image, mask_to_trace_image
from app.prompt_builder import apply_trigger, build_prompt
from app.raster_export import export_pngs
from app.recolor import RecolorError, recolor_svg, validate_hex
from app.safety import safe_resolve
from app.vectorize import optimize_svg, vectorize

logger = logging.getLogger(__name__)


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load profiles (fast, no GPU), start idle monitor. Model loads lazily on first request."""
    model_manager.load_profiles()
    monitor = asyncio.create_task(_idle_monitor())
    yield
    monitor.cancel()
    try:
        await monitor
    except asyncio.CancelledError:
        pass
    model_manager.sleep()


app = FastAPI(
    title="IconGen SVG Generator",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Background idle monitor ────────────────────────────────────────────────────

async def _idle_monitor() -> None:
    """Unload model after IDLE_UNLOAD_SECONDS of inactivity. Checks every 30 s."""
    while True:
        await asyncio.sleep(30)
        if settings.idle_unload_seconds <= 0:
            continue
        await model_manager.sleep_if_idle(settings.idle_unload_seconds)


# ── Request / Response models ──────────────────────────────────────────────────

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

    @field_validator("name")
    @classmethod
    def validate_name(cls, v):
        forbidden = set('/\\')
        if any(c in forbidden for c in v):
            raise ValueError(
                "name must not contain path separators (/ or \\). "
                f"Got: {v!r}"
            )
        if ".." in v:
            raise ValueError(f"name must not contain '..'. Got: {v!r}")
        if "\x00" in v:
            raise ValueError("name must not contain null bytes.")
        return v


class BatchItem(BaseModel):
    name: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    seed: Optional[int] = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, v):
        forbidden = set('/\\')
        if any(c in forbidden for c in v):
            raise ValueError(
                "name must not contain path separators (/ or \\). "
                f"Got: {v!r}"
            )
        if ".." in v:
            raise ValueError(f"name must not contain '..'. Got: {v!r}")
        if "\x00" in v:
            raise ValueError("name must not contain null bytes.")
        return v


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


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    gpu_available = torch.cuda.is_available()
    return {
        "ok": True,
        "model_loaded": model_manager.is_loaded(),
        "idle_seconds": model_manager.idle_seconds(),
        "active_requests": model_manager.active_count(),
        "gpu_available": gpu_available,
        "gpu_name": torch.cuda.get_device_name(0) if gpu_available else None,
    }


@app.get("/profiles")
def list_profiles():
    return {"profiles": model_manager.get_profiles()}


@app.post("/reload-profiles")
def reload_profiles():
    """Reload profile JSON files from disk without restarting the service."""
    model_manager.load_profiles()
    return {"ok": True, "profiles": sorted(model_manager.get_profiles().keys())}


@app.post("/wake")
async def wake_model():
    """Explicitly load the model. Returns immediately if already loaded.
    Use this to pre-warm before the first generation so callers don't see cold-start latency."""
    load_seconds = await model_manager.wake()
    return {
        "ok": True,
        "model_loaded": model_manager.is_loaded(),
        "load_seconds": round(load_seconds, 2),
    }


@app.post("/sleep")
def sleep_model():
    """Explicitly unload the model and free VRAM immediately."""
    was_loaded = model_manager.is_loaded()
    model_manager.sleep()
    return {"ok": True, "was_loaded": was_loaded}


@app.post("/generate-svg")
async def generate_svg(req: GenerateRequest):
    await model_manager.wake()          # no-op if already loaded
    model_manager.update_activity()
    model_manager.begin_request()
    try:
        result = await asyncio.to_thread(
            _run_generation,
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
    finally:
        model_manager.end_request()


@app.post("/batch-generate-svg")
async def batch_generate_svg(req: BatchGenerateRequest):
    await model_manager.wake()          # no-op if already loaded
    model_manager.update_activity()
    model_manager.begin_request()
    try:
        results = []
        errors = []
        for item in req.items:
            try:
                result = await asyncio.to_thread(
                    _run_generation,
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
                model_manager.update_activity()
            except Exception as e:
                errors.append({"name": item.name, "error": str(e)})
        return {"ok": len(errors) == 0, "results": results, "errors": errors}
    except (ValueError, RecolorError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        model_manager.end_request()


# ── Debug instrumentation ──────────────────────────────────────────────────────

def _dump_debug(raw_img, cleaned_img, dump_dir: Path, name: str, threshold: int) -> None:
    """Dump raw SD output, cleaned image, and pixel-statistics JSON for diagnosis.

    Evidence at the SD→cleanup boundary: lets us see whether SD produced a clean
    white-background icon (→ cleanup bug if cleaned is all-opaque) or a dark/full-bleed
    image (→ SD/prompt problem).
    """
    import json as _json

    import cv2
    import numpy as np

    dump_dir.mkdir(parents=True, exist_ok=True)

    raw_rgba = raw_img.convert("RGBA")
    raw_arr = np.array(raw_rgba)
    rgb = raw_arr[:, :, :3].astype(np.float32)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    gray8 = lum.astype(np.uint8)
    gray_norm = cv2.normalize(gray8, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    otsu_val, _ = cv2.threshold(gray_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    cleaned_arr = np.array(cleaned_img.convert("RGBA"))
    alpha = cleaned_arr[:, :, 3]

    stats = {
        "raw_sd": {
            "lum_min": round(float(lum.min()), 1),
            "lum_max": round(float(lum.max()), 1),
            "lum_mean": round(float(lum.mean()), 1),
            "frac_near_white_gt200": round(float((lum > 200).mean()), 3),
            "frac_near_black_lt50": round(float((lum < 50).mean()), 3),
            "frac_below_profile_threshold": round(float((lum <= threshold).mean()), 3),
        },
        "cleanup": {
            "profile_threshold": threshold,
            "otsu_val_on_normalized": round(float(otsu_val), 1),
            "frac_opaque": round(float((alpha == 255).mean()), 3),
            "frac_transparent": round(float((alpha == 0).mean()), 3),
        },
    }

    raw_rgba.save(str(dump_dir / f"{name}__raw.png"))
    # Composite cleaned (black-on-transparent) over white so it's easy to eyeball
    white = np.full_like(cleaned_arr, 255)
    a = (alpha / 255.0)[:, :, None]
    composited = (cleaned_arr * a + white * (1 - a)).astype(np.uint8)
    composited[:, :, 3] = 255
    from PIL import Image as _Image
    _Image.fromarray(composited, "RGBA").save(str(dump_dir / f"{name}__cleaned.png"))
    (dump_dir / f"{name}__stats.json").write_text(_json.dumps(stats, indent=2))
    logger.info("DEBUG dump %s -> %s", name, stats)


# ── Core generation pipeline ───────────────────────────────────────────────────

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
    """Full generation pipeline for one icon. Runs in a thread pool. Returns response dict."""
    profile = model_manager.get_profile(profile_name)
    store = AssetStore()

    # 1. Build prompt (prepend the LoRA trigger word if one is configured)
    full_prompt, neg_prompt = build_prompt(profile, prompt)
    full_prompt = apply_trigger(full_prompt, settings.lora_trigger)

    # 2. Generate image via SD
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

    # 3. Clean image (grayscale, threshold, despeckle, transparent background)
    cleaned = cleanup_image(
        gen_result.image,
        threshold=profile["threshold"],
        despeckle=profile["despeckle"],
    )

    # 3b. DEBUG: dump raw SD output + cleaned image + pixel stats for diagnosis
    if settings.debug_dump:
        output_root = settings.allowed_output_root.resolve()
        dump_dir = safe_resolve(export_path, output_root) if export_path else output_root / "png"
        _dump_debug(gen_result.image, cleaned, dump_dir, name, profile["threshold"])

    # 4. Save temp PNG for VTracer (reads from file, not memory).
    #    VTracer's binary colormode traces RGB and ignores alpha, so render the cleaned
    #    mask as black-shape-on-white RGB — otherwise it traces one solid full-canvas path.
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_png = Path(tmp.name)
    mask_to_trace_image(cleaned).save(str(tmp_png), format="PNG")

    try:
        # 5. Vectorize PNG → SVG
        vtracer_opts = profile.get("vtracer_overrides", {})
        svg_str = vectorize(tmp_png, vtracer_opts)
    finally:
        tmp_png.unlink(missing_ok=True)

    # 6. Recolor SVG paths with color_palette (source of truth for colors)
    svg_str = recolor_svg(svg_str, color_palette)

    # 7. Optimize with SVGO
    svg_str = optimize_svg(svg_str)

    # 8. Write SVG to disk
    asset_id = str(uuid.uuid4())
    svg_path = store.write_svg(name, svg_str, export_path)

    # 9. Export multi-size transparent PNGs
    output_root = settings.allowed_output_root.resolve()
    if export_path:
        png_dir = safe_resolve(export_path, output_root)
    else:
        png_dir = output_root / "png"
    png_paths = export_pngs(svg_str, export_sizes, png_dir, name)

    # 10. Write metadata JSON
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
