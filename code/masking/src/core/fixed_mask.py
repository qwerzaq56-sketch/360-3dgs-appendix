"""A fixed mask by vote (docs: KR4Z6 fixedmask.html): what sits on the same pixels in most frames of a camera.

A selfie stick is fixed to the camera, so it is on the same pixels of every frame of one camera folder; a street
lamp "black pole" also finds moves across the frames. So: of a camera's frames, the pixels a mask covers in at
least *share* of them. ``cli fixed`` and the app's Fixed special Object both use :func:`vote`.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np

from src.core.refine import grow_mask
from src.engine.imageio import resize_mask

SHARE = 60.0  # % of a camera's frames a pixel must be masked in (0022 "black pole": 93 of 94 frames)


def camera_of(key: str) -> str:
    """A key's camera folder (``cam0/00011.jpg`` -> ``cam0``; "" for a folder without camera folders)."""
    return key.rsplit("/", 1)[0] if "/" in key else ""


def vote(masks: Iterable[Optional[np.ndarray]], share: float = SHARE, grow: int = 0,
         size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """True where at least *share* % of *masks* are (None = a frame with no mask, counted as not there), at
    *size* (h, w; default the first mask's), then grown by *grow* px."""
    count = None
    n = 0
    for m in masks:
        n += 1
        if m is None:
            continue
        if size is None:
            size = m.shape[:2]
        m = resize_mask(m.astype(bool), size)
        count = m.astype(np.uint16) if count is None else count + m
    if count is None:
        return np.zeros(size or (1, 1), bool)
    return grow_mask(count >= max(1.0, share / 100.0 * n), int(grow))
