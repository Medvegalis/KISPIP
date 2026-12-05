"""Test helpers.

`tempfile.mkdtemp` creates 0o700 directories; a restricted filesystem (and some
antivirus setups) refuses writes inside them. Plain mkdir under .tmp/ does not.
"""

import os
import shutil
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent / ".tmp"


def make_dir(prefix: str = "t") -> Path:
    path = _ROOT / f"{prefix}{os.getpid()}-{time.time_ns()}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def remove_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
