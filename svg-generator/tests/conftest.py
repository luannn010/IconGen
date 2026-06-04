"""
Pytest configuration — pre-mock GPU-dependent libraries so all unit tests
run on any machine (no CUDA, no GPU, no torch install required).

The mocks are injected into sys.modules BEFORE any test module is imported,
using setdefault so a real installation (e.g. in the WSL .venv) takes
precedence and the mocks only activate when the real packages are absent.
"""
import sys
from unittest.mock import MagicMock

_GPU_MODULES = [
    "torch",
    "torch.cuda",
    "torch.nn",
    "diffusers",
    "diffusers.schedulers",
    "transformers",
    "accelerate",
    "safetensors",
]

for _mod in _GPU_MODULES:
    sys.modules.setdefault(_mod, MagicMock())
