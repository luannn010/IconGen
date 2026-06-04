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
        raise SafetyError("Path must not be empty.")

    path = Path(relative_path)

    # On Windows, Path('/etc/passwd').is_absolute() returns False (no drive letter),
    # but the path still starts with '/' which is a Unix-style absolute path.
    # Check both the pathlib flag and the raw string prefix.
    if path.is_absolute() or relative_path.startswith("/") or relative_path.startswith("\\"):
        raise SafetyError(
            f"absolute paths are not allowed. Got: {relative_path!r}"
        )

    if path.drive:
        raise SafetyError(
            f"Paths with drive letters are not allowed. Got: {relative_path!r}"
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
