"""Frames marked elsewhere (a review tool) to fix here: ``python -m src.main <folder> --frames <list>`` (p238).

*list*: a UTF-8 text file, one image key a line as the folder names it (``cam0/00011.jpg``, ``/`` or ``\\``),
optionally a tab and a note; empty lines and lines starting with ``#`` are skipped. Or the keys themselves,
joined by commas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple


def read_marked(arg: str) -> Dict[str, str]:
    """{image key: note} from *arg* (a list file, or keys joined by commas), in their order."""
    p = Path(arg)
    lines = p.read_text(encoding="utf-8-sig").splitlines() if p.is_file() else arg.split(",")
    out: Dict[str, str] = {}
    for line in lines:
        key, _, note = line.partition("\t")
        key = key.strip().replace("\\", "/")
        if key and not key.startswith("#"):
            out[key] = note.strip()
    return out


def match_marked(marked: Dict[str, str], keys: Sequence[str]) -> Tuple[Dict[str, str], list]:
    """The *marked* frames found among *keys* (case aside, in the folder's order), and the names not found."""
    by_lower = {k.lower(): k for k in keys}
    found = {by_lower[m.lower()]: note for m, note in marked.items() if m.lower() in by_lower}
    order = {k: i for i, k in enumerate(keys)}
    return dict(sorted(found.items(), key=lambda kv: order[kv[0]])), [m for m in marked if m.lower() not in by_lower]
