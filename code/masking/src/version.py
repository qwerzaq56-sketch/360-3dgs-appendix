"""The running version, for the window title, Help > About and the log.

- A portable build: its ``VERSION`` file (written by ``tools/make_portable.py``, e.g. ``v0.5.1``).
- A git checkout: ``git describe`` against release tags (``v0.5.1`` on the tag; ``v0.5.1-3-g1a2b3c4`` three commits
  after it, the dev build).
- Otherwise ``pyproject.toml``'s version.
"""

from __future__ import annotations

import functools
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The command-line contract the batch tool relies on (docs/CLI_CONTRACT.md): raised when run / preset list change.
CLI_CONTRACT = 13  # 2 (p127): the lens step masks 5 % of the radius, not 2 %; 3 (p130): run's masks_sfm/ (SfM circle); 4 (p131): 7 %; 5 (p240): person.fixed; 6 (p246): person.cars, person.nadir; 7 (p249): sky.wires; 8 (p279): the app's --load-masks; 9 (p283): runtime / models found above the app, no junction; 10 (p286): person.seam; 11 (p302): person.fixed_image; 12 (p304): sky.model_input (640); 13 (p306): person.stick


@functools.lru_cache(maxsize=1)
def app_version() -> str:
    file = ROOT / "VERSION"
    if file.is_file():
        text = file.read_text(encoding="utf-8").strip()
        if text:
            return text
    if (ROOT / ".git").exists():
        try:
            out = subprocess.run(
                ["git", "-C", str(ROOT), "describe", "--tags", "--match", "v[0-9]*.[0-9]*.[0-9]*"],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        with open(ROOT / "pyproject.toml", "rb") as f:
            return "v" + tomllib.load(f)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return "unknown"
