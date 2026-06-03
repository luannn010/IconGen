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
