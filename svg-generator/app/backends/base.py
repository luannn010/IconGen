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

    @abstractmethod
    def unload(self) -> None:
        """Release pipeline reference. Caller handles torch.cuda.empty_cache()."""
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """True once load() has completed successfully."""
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__
