"""Shared CLI setup: run from the repository root so relative paths in the configs work."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def setup(config_path: str) -> str:
    """Resolve the config path against the caller's cwd, then chdir to the repo root."""
    cfg = str(Path(config_path).resolve())
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return cfg


sys.path.insert(0, str(ROOT))
