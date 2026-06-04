"""Tests for lazy model loading, wake/sleep lifecycle, and idle tracking."""
import asyncio
import time
from unittest.mock import MagicMock, patch

import pytest

from app import model_manager


@pytest.fixture(autouse=True)
def reset_state():
    """Reset all module-level state before and after each test."""
    model_manager.backend = None
    model_manager.profiles = {}
    model_manager._last_activity = None
    model_manager._active_count = 0
    model_manager._load_lock = asyncio.Lock()
    yield
    model_manager.backend = None
    model_manager._last_activity = None
    model_manager._active_count = 0


# ── is_loaded ──────────────────────────────────────────────────────────────────

def test_is_loaded_false_initially():
    assert model_manager.is_loaded() is False


def test_is_loaded_true_when_backend_present_and_loaded():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    assert model_manager.is_loaded() is True


def test_is_loaded_false_when_backend_exists_but_not_loaded():
    mock = MagicMock()
    mock.is_loaded = False
    model_manager.backend = mock
    assert model_manager.is_loaded() is False


# ── idle_seconds ───────────────────────────────────────────────────────────────

def test_idle_seconds_none_before_any_load():
    assert model_manager.idle_seconds() is None


def test_idle_seconds_increases_with_time():
    model_manager._last_activity = time.monotonic() - 10.0
    idle = model_manager.idle_seconds()
    assert idle is not None
    assert idle >= 10.0


def test_update_activity_resets_idle_timer():
    model_manager._last_activity = time.monotonic() - 100.0
    model_manager.update_activity()
    assert model_manager.idle_seconds() < 1.0


# ── request accounting ─────────────────────────────────────────────────────────

def test_active_count_starts_at_zero():
    assert model_manager.active_count() == 0


def test_begin_and_end_request_increment_decrement():
    model_manager.begin_request()
    assert model_manager.active_count() == 1
    model_manager.begin_request()
    assert model_manager.active_count() == 2
    model_manager.end_request()
    assert model_manager.active_count() == 1
    model_manager.end_request()
    assert model_manager.active_count() == 0


def test_end_request_does_not_go_below_zero():
    model_manager._active_count = 0
    model_manager.end_request()
    assert model_manager.active_count() == 0


# ── sleep ──────────────────────────────────────────────────────────────────────

def test_sleep_calls_unload_and_clears_state():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    model_manager._last_activity = time.monotonic()

    model_manager.sleep()

    assert model_manager.backend is None
    assert model_manager._last_activity is None
    mock.unload.assert_called_once()


def test_sleep_is_safe_when_already_unloaded():
    model_manager.backend = None
    model_manager._last_activity = None
    model_manager.sleep()  # must not raise
    assert model_manager.backend is None


# ── wake ───────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_wake_loads_model_and_returns_positive_elapsed():
    with patch("app.model_manager.DiffusersBackend") as MockBackend:
        mock_b = MagicMock()
        mock_b.is_loaded = True
        MockBackend.return_value = mock_b

        elapsed = await model_manager.wake()

    assert elapsed >= 0.0
    assert model_manager.backend is mock_b
    assert model_manager._last_activity is not None


@pytest.mark.asyncio
async def test_wake_returns_zero_when_already_loaded():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    model_manager._last_activity = time.monotonic()

    elapsed = await model_manager.wake()

    assert elapsed == 0.0


@pytest.mark.asyncio
async def test_wake_refreshes_activity_even_when_already_loaded():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    model_manager._last_activity = time.monotonic() - 200.0

    await model_manager.wake()

    assert model_manager.idle_seconds() < 1.0


# ── sleep_if_idle ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_sleep_if_idle_returns_false_when_not_loaded():
    model_manager.backend = None
    result = await model_manager.sleep_if_idle(300)
    assert result is False


@pytest.mark.asyncio
async def test_sleep_if_idle_returns_false_when_not_idle_enough():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    model_manager._last_activity = time.monotonic() - 5.0  # only 5s idle, threshold 300

    result = await model_manager.sleep_if_idle(300)

    assert result is False
    assert model_manager.is_loaded() is True


@pytest.mark.asyncio
async def test_sleep_if_idle_unloads_when_threshold_exceeded():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    model_manager._last_activity = time.monotonic() - 400.0  # 400s > 300s

    result = await model_manager.sleep_if_idle(300)

    assert result is True
    assert model_manager.backend is None
    mock.unload.assert_called_once()


@pytest.mark.asyncio
async def test_sleep_if_idle_skips_when_requests_in_flight():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    model_manager._last_activity = time.monotonic() - 400.0
    model_manager._active_count = 1

    result = await model_manager.sleep_if_idle(300)

    assert result is False
    assert model_manager.is_loaded() is True


# ── get_backend ────────────────────────────────────────────────────────────────

def test_get_backend_raises_when_not_loaded():
    with pytest.raises(RuntimeError, match="not loaded"):
        model_manager.get_backend()


def test_get_backend_returns_backend_when_loaded():
    mock = MagicMock()
    mock.is_loaded = True
    model_manager.backend = mock
    assert model_manager.get_backend() is mock
