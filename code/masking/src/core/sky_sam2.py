"""SAM2 on a sky mask after By Color (p111): the sky pieces By Color left out because their colors are not in the
preset (deep blue, darker clouds) come back as SAM2 sees them.

The way the app's Ctrl+click works (a point on its own, the best-scored piece), placed without a person: the frame
in full-resolution tiles; in each tile with both sky and not-sky, every sky piece deep enough to be sure of gets one
click at its innermost point. SAM2 there takes the whole sky it belongs to; what it adds is kept only where the
caller allows (inside the sky model's mask, not where the tree tips were taken out).

Measured on the 0022 sky truth (12 crops, after p110): missed 1.13 -> 0.34 %, spill 0.85 -> 0.92 %; about 14 clicks
and 1.6 s a 3840² frame on an RTX 2060 SUPER (sam2.1 hiera tiny, 0.6 GB), about 10x that on the CPU. The same click
on the whole frame at the app's 1024 px working size: spill 0.61 % at the edge alone (a coarse edge), not used.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.core.project import Point
from src.parts import CHECKPOINTS

SAM2_TILES = {"tile": 1024, "step": 768, "min_depth": 15, "max_per": 4}
SKY_SAM2 = CHECKPOINTS / "sam2" / "sam2.1_hiera_tiny.pt"  # the measured one
SKY_GPU_NEEDED = 1.0  # GB of GPU memory free to start (it takes about 0.6)
# what finish_sky gives: raised by one whenever its result changes, the app keeps it in its finish fingerprint
# (getattr(sky_sam2, "FINISH_VERSION", 1)) so finishes made by older code are made again. 2 = p181 (SAM2 trim),
# 3 = p192 (By Color again from its own edge), 4 = p194 (no tree tips),
FINISH_VERSION = 5  # 5 = p196 (px values scaled to the image's size)
# p192: By Color a second time, its band this many times the preset's and measured from the first result's edge.
# The model misses thin tree tips as far as they reach (its input is 320 px: 12 px of a 3840² frame a cell), beyond
# the first band; once By Color has moved the edge into them, a wider band from there reaches the rest. Again with
# the same band does not (a gap of clean sky wider than the band stops it), nor narrowing bands (30-20-15-10).
# 0022 truth (6 frames, auto rules): spill 1.04 -> 1.11 %, missed 0.75 -> 0.72 % against p181's By Color + tree tips
# + SAM2 trim; the leaf tips of 00489 x2694 y860 out, the lens rim's flare band as before. The tips on top of this
# (spill 1.05 %, missed 0.76 %) were no better: gone in p194
BY_COLOR_AGAIN = 2


def _starts(size: int, tile: int, step: int) -> List[int]:
    """Tile origins along one side: every *step*, the last one flush with the end."""
    if size <= tile:
        return [0]
    out = list(range(0, size - tile + 1, step))
    if out[-1] != size - tile:
        out.append(size - tile)
    return out


def sam2_tiles(engine, image: np.ndarray, sky: np.ndarray, allowed: np.ndarray, tile: int = 1024, step: int = 768,
               min_depth: float = 15, max_per: int = 4) -> Tuple[np.ndarray, int]:
    """(*sky* with what SAM2 adds inside *allowed*, clicks). *engine*: ``set_image(rgb)`` and
    ``predict(points, box, seed)`` -> Variants, best first (src/engine/inference.py). In each *tile* (every *step*
    px) whose sky is 1-99 %, the *max_per* largest sky pieces with a point at least *min_depth* px from their edge
    each get a positive click there. Of SAM2's variants the one that overlaps the clicked piece best (IoU) is kept,
    not the best-scored (p167): a click on a small deep blue gap between thin clouds made SAM2 score that gap
    (578 px) 0.59 and the whole sky (761,314 px) 0.004, and the sky along the tree line it would have brought back
    stayed out (0015 00154)."""
    sky = sky.astype(bool)
    h, w = sky.shape
    add = np.zeros_like(sky)
    clicks = 0
    for y0 in _starts(h, tile, step):
        for x0 in _starts(w, tile, step):
            sl = (slice(y0, y0 + tile), slice(x0, x0 + tile))
            part = sky[sl]
            if not 0.01 <= part.mean() <= 0.99:
                continue
            n, lbl, stats, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
            points = []
            for i in (np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:max_per] + 1):
                inner = cv2.distanceTransform(np.pad(lbl == i, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
                if inner.max() >= min_depth:
                    y, x = np.unravel_index(inner.argmax(), inner.shape)
                    points.append((Point(float(x), float(y), True), lbl == i))
            if not points:
                continue
            engine.set_image(np.ascontiguousarray(image[sl][..., :3]))
            for p, piece in points:
                variants = engine.predict((p,), None, None)
                if variants:
                    add[sl] |= _closest(variants, piece)
                clicks += 1
    return sky | (add & allowed.astype(bool)), clicks


def _closest(variants, piece: np.ndarray) -> np.ndarray:
    """The variant's mask that overlaps *piece* (the clicked sky piece) best, by IoU; ties: the earlier one."""
    best, best_iou = None, -1.0
    n = int(piece.sum())
    for v in variants:
        m = np.asarray(v.mask, bool)
        inter = int((m & piece).sum())
        iou = inter / (n + int(m.sum()) - inter) if n else 0.0
        if iou > best_iou:
            best, best_iou = m, iou
    return best


def finish_sky(full: np.ndarray, rgb: np.ndarray, color: dict, tree_tips: bool, engine) -> Tuple[np.ndarray, int]:
    """The sky model's full-resolution mask *full* finished the way ``cli sky --color-preset`` and the app's Sky
    Object do it (one function, so both make the same pixels): :func:`by_color_twice`, then SAM2 (*engine*) on the
    sky pieces By Color left out, kept inside the model's mask. *tree_tips* is not used (the rule is gone since
    p194; the argument stays for the app). Returns (mask, SAM2 clicks)."""
    from src.core.refine import sky_scale

    out = by_color_twice(full, rgb, color)
    return sam2_tiles(engine, rgb, out, full, **sam2_tiles_at(sky_scale(rgb.shape)))


def by_color_twice(full: np.ndarray, rgb: np.ndarray, color: dict) -> np.ndarray:
    """:func:`finish_sky`'s part on the CPU (p226: apart, so a batch makes it for the next frames while SAM2 has
    this one): By Color (*color*: a preset as the app saves it) twice, the second band :data:`BY_COLOR_AGAIN`
    times as wide from the first result's edge (p192). The band is px of a 3840 px frame, scaled to *rgb*'s size
    (p196, :func:`src.core.refine.sky_scale`)."""
    from src.core.refine import apply_by_color, color_settings, near_edge, range_selection, sky_scale

    s = sky_scale(rgb.shape)
    by_color = color_settings(color)
    if by_color.get("color_band_on", True) and by_color.get("color_band", 30) > 0:  # p192: no band, no second pass
        band = by_color["color_band"] = max(1, round(by_color.get("color_band", 30) * s))
        # p223: the colors only where the bands reach (the same pixels, about half the time)
        first = near_edge(full, band)
        sel = range_selection(rgb, by_color, where=first)
        out = apply_by_color(full, rgb, by_color, sel, first)
        second = near_edge(out, BY_COLOR_AGAIN * band)
        sel |= range_selection(rgb, by_color, where=second & ~first)
        return apply_by_color(out, rgb, dict(by_color, color_band=BY_COLOR_AGAIN * band), sel, second)
    return apply_by_color(full, rgb, by_color, range_selection(rgb, by_color))


def sam2_tiles_at(s: float) -> dict:
    """:data:`SAM2_TILES` at scale *s* (p196): the piece depth scaled, the tiles not (SAM2 sees each at 1024 px
    anyway; on SkyFinder's 305 frames tiles scaled too gave spill 3.88 % against 3.77, missed 1.43 against 1.44)."""
    return dict(SAM2_TILES, min_depth=SAM2_TILES["min_depth"] * s)
