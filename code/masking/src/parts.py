"""Where the models are (p283). A portable unpacked whole has them in ``app/checkpoints``; the batch tool's "get tools"
keeps one shared copy per content instead (``<repo>/models/<name>/<top>/app/checkpoints``, the app in
``<repo>/tools/masking/<version>/``), found from the names in the portable's PARTS.json, no junction needed.
The launcher finds ``runtime/<name>`` the same way (tools/make_portable.py)."""

import json
from pathlib import Path
from typing import Optional

APP = Path(__file__).resolve().parents[1]
UP = 4  # folders above the portable searched for runtime/ and models/
OWN_PROBE = Path("sam2") / "sam2.1_hiera_tiny.pt"  # checkpoints/ with this is a real one (not EXPECTED.json alone)


def shared(kind: str, rel: str, app: Path = APP) -> Optional[Path]:
    """*rel* inside the shared ``<kind>/<name>`` part this portable's PARTS.json names, directly or under its one top
    folder (any name), in the portable folder or up to UP folders above; None if not there."""
    top = app.parent
    try:
        name = json.loads((top / "PARTS.json").read_text(encoding="utf-8"))[kind]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for base in [top, *top.parents][:UP + 1]:
        d = base / kind / name
        if d.is_dir():
            for c in (d, *sorted(p for p in d.iterdir() if p.is_dir())):
                if (c / rel).exists():
                    return c / rel
    return None


def checkpoints(app: Path = APP) -> Path:
    """The checkpoints folder: the app's own when it has the models, else the shared models part, else the app's."""
    own = app / "checkpoints"
    if (own / OWN_PROBE).is_file():
        return own
    return shared("models", "app/checkpoints", app) or own


CHECKPOINTS = checkpoints()
