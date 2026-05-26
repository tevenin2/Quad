"""Import the external `mujoco` package despite the legacy local folder.

The original repository has a top-level directory named ``mujoco``. That
shadows the PyPI package when commands run from the repository root. The new
Gymnasium environment needs the external package, so imports go through this
small guard.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def import_external_mujoco():
    repo_root = Path(__file__).resolve().parents[2]
    legacy_init = repo_root / "mujoco" / "__init__.py"

    existing = sys.modules.get("mujoco")
    existing_file = Path(getattr(existing, "__file__", "")) if existing else None
    if existing_file and existing_file == legacy_init:
        del sys.modules["mujoco"]

    old_path = list(sys.path)
    try:
        sys.path = [
            item
            for item in sys.path
            if item
            and Path(item).resolve() != repo_root
            and Path(item).resolve() != Path.cwd().resolve()
        ]
        return importlib.import_module("mujoco")
    finally:
        sys.path = old_path

