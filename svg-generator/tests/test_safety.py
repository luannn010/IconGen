"""Tests for path traversal protection. Run: pytest tests/test_safety.py -v"""
import pytest
from pathlib import Path
from app.safety import safe_resolve, SafetyError


def test_safe_path_inside_sandbox(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    result = safe_resolve("icons/my-icon.svg", sandbox)
    assert result == sandbox / "icons" / "my-icon.svg"


def test_safe_nested_path(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    result = safe_resolve("a/b/c/file.png", sandbox)
    assert result == sandbox / "a" / "b" / "c" / "file.png"


def test_rejects_absolute_path(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    with pytest.raises(SafetyError, match="absolute"):
        safe_resolve("/etc/passwd", sandbox)


def test_rejects_dotdot_traversal(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    with pytest.raises(SafetyError, match="traversal"):
        safe_resolve("../outside.txt", sandbox)


def test_rejects_dotdot_in_middle(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    with pytest.raises(SafetyError, match="traversal"):
        safe_resolve("icons/../../outside.txt", sandbox)


def test_rejects_symlink_escape(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    link = sandbox / "evil_link"
    link.symlink_to(outside)
    with pytest.raises(SafetyError, match="traversal"):
        safe_resolve("evil_link/secret.txt", sandbox)


def test_rejects_empty_path(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    with pytest.raises(SafetyError):
        safe_resolve("", sandbox)


def test_dot_resolves_to_sandbox(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    result = safe_resolve(".", sandbox)
    assert result == sandbox


def test_path_with_spaces_ok(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    result = safe_resolve("my icons/home icon.svg", sandbox)
    assert result == sandbox / "my icons" / "home icon.svg"


def test_rejects_drive_letter_path(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    # Windows drive-relative path — should be rejected on all platforms
    with pytest.raises(SafetyError):
        safe_resolve("C:relative", sandbox)
