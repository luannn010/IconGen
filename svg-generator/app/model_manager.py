"""Lazy-loading model manager with idle hibernation.

Public API
----------
load_profiles()         — load JSON profiles from disk (fast, no GPU, call at startup)
wake()                  — async: load model if not loaded; returns elapsed load seconds
sleep()                 — sync: unload model, free VRAM
sleep_if_idle(secs)     — async: sleep only if idle > secs and no active requests
update_activity()       — reset idle timer (call at start of each generation)
idle_seconds()          — seconds since last activity, None if never loaded this cycle
is_loaded()             — True iff backend is ready
begin_request()         — increment in-flight counter before dispatching to thread
end_request()           — decrement in-flight counter in finally block
active_count()          — current in-flight request count
get_backend()           — returns loaded backend or raises RuntimeError
get_profiles()          — returns loaded profiles dict
get_profile(name)       — returns single profile dict or raises ValueError
"""
import asyncio
import gc
import json
import logging
import time
from typing import Dict, Optional

import torch

from app.backends.base import ModelBackend
from app.backends.diffusers_backend import DiffusersBackend
from app.config import settings

logger = logging.getLogger(__name__)

# ── Mutable state ──────────────────────────────────────────────────────────────

backend: Optional[ModelBackend] = None
profiles: Dict[str, dict] = {}

# asyncio.Lock — safe to create at module level on Python 3.10+
_load_lock: asyncio.Lock = asyncio.Lock()
_last_activity: Optional[float] = None
_active_count: int = 0  # generation calls currently in-flight


# ── Profiles ───────────────────────────────────────────────────────────────────

def load_profiles() -> None:
    """Load style profiles from disk. Fast — no GPU needed. Call once at startup."""
    global profiles
    profiles_dir = settings.profiles_dir
    if not profiles_dir.exists():
        raise FileNotFoundError(f"Profiles directory not found: {profiles_dir}")

    loaded: Dict[str, dict] = {}
    for json_file in sorted(profiles_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        loaded[data["name"]] = data

    if not loaded:
        raise ValueError(f"No profile JSON files found in {profiles_dir}")

    profiles = loaded
    logger.info("Profiles loaded: %s", sorted(profiles))


def get_profiles() -> Dict[str, dict]:
    if not profiles:
        raise RuntimeError("Profiles not loaded. Call load_profiles() first.")
    return profiles


def get_profile(name: str) -> dict:
    p = profiles.get(name)
    if p is None:
        available = ", ".join(profiles.keys())
        raise ValueError(f"Unknown profile {name!r}. Available: {available}")
    return p


# ── Model lifecycle ────────────────────────────────────────────────────────────

async def wake() -> float:
    """Ensure the model is loaded. Returns load time in seconds (0.0 if already up).

    Concurrent callers block on _load_lock — only one load occurs at a time.
    Always updates last_activity on return.
    """
    global backend, _last_activity
    async with _load_lock:
        if backend is not None and backend.is_loaded:
            _last_activity = time.monotonic()
            return 0.0

        logger.info("Waking model (cold start)...")
        t0 = time.monotonic()
        b = DiffusersBackend()
        await asyncio.to_thread(b.load)   # blocking GPU load — runs in thread pool
        backend = b
        elapsed = time.monotonic() - t0
        _last_activity = time.monotonic()
        logger.info("Model loaded in %.1fs", elapsed)
        return elapsed


def sleep() -> None:
    """Unload the model and free VRAM.

    In-flight requests hold their own local reference to the pipeline so they
    complete safely. The next request triggers a fresh wake().
    """
    global backend, _last_activity
    if backend is not None:
        backend.unload()
        backend = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _last_activity = None
    logger.info("Model unloaded, VRAM freed")


async def sleep_if_idle(threshold_seconds: float) -> bool:
    """Sleep only if idle longer than threshold and no requests are in-flight.

    Returns True if the model was actually unloaded.
    Re-checks conditions inside the lock to prevent races with concurrent wake() calls.
    """
    if not is_loaded() or _active_count > 0:
        return False
    idle = idle_seconds()
    if idle is None or idle < threshold_seconds:
        return False
    async with _load_lock:
        # Re-check inside lock — a concurrent wake() may have just refreshed activity
        idle_now = idle_seconds()
        if (
            is_loaded()
            and _active_count == 0
            and idle_now is not None
            and idle_now >= threshold_seconds
        ):
            logger.info("Auto-sleeping after %.0fs idle", idle_now)
            sleep()
            return True
    return False


# ── Activity tracking ──────────────────────────────────────────────────────────

def update_activity() -> None:
    """Reset the idle timer. Call at the start of each generation request."""
    global _last_activity
    _last_activity = time.monotonic()


def idle_seconds() -> Optional[float]:
    """Seconds since last activity. None if the model was never loaded this cycle."""
    if _last_activity is None:
        return None
    return time.monotonic() - _last_activity


def is_loaded() -> bool:
    return backend is not None and backend.is_loaded


# ── Request accounting ─────────────────────────────────────────────────────────

def begin_request() -> None:
    """Increment in-flight counter. Call before dispatching generation to thread."""
    global _active_count
    _active_count += 1


def end_request() -> None:
    """Decrement in-flight counter. Always call in a finally block."""
    global _active_count
    _active_count = max(0, _active_count - 1)


def active_count() -> int:
    return _active_count


# ── Backend accessor ───────────────────────────────────────────────────────────

def get_backend() -> ModelBackend:
    if backend is None or not backend.is_loaded:
        raise RuntimeError("Model not loaded. Call wake() first.")
    return backend
