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
            safety_checker=None,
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

    def unload(self) -> None:
        """Release pipeline reference so Python GC can free VRAM on next empty_cache()."""
        self._pipeline = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded
