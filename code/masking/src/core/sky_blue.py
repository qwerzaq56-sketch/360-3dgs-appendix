"""The sky's saturated blues picked once per dataset (p167), added to a By Color preset's picked colors.

A By Color preset's sky colors come from the scene they were picked in (``sky 8 colors + bright 205``: 0022's pale,
cloudy sky). In a scene with a clear, deep blue sky (0015) that blue is 10-22 Lab from every picked color, so in the
Near edge band By Color takes it out as B: a strip of sky along the tree line, too thin (8-15 px deep) for the SAM2
step to click into.

Here the sure sky (more than *sure* px inside the sky model's mask) of a few frames spread over the dataset gives
the colors: only the saturated blues (Lab chroma at least *chroma*, b* below 0), most common first, until what the
next one would cover less than *share* of them. Grays and whites stay By Color's brightness range's (the colors that
overlapped the tree's mixed edge pixels when picking every color automatically was tried, sky.html 5.5). A color is
dropped when more than *tree_hit* of the sure not-sky (as far outside the mask) is within the preset's tolerance.

Measured (the workflow site's skyblue.html): 0022 truth spill 1.01 %, missed 0.28 %, edge F@2 0.944 (the preset
alone 0.93 / 0.34 / 0.937); 0015's deep blue strip along the tree line stays sky. :mod:`src.core.sky_auto` picks
every color and the brightness instead (``--auto-rules``).
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import cv2
import numpy as np

SKY_BLUES = {"frames": 12, "sure": 40, "chroma": 30.0, "share": 0.05, "most": 8, "tree_hit": 0.001, "smooth": 4.0,
             "every": 4}


def _lab(rgb: np.ndarray) -> np.ndarray:
    """L* 0-100, a*, b* around 0 (OpenCV's 8-bit Lab, as By Color measures it)."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def _to_rgb(lab: np.ndarray) -> List[int]:
    px = np.array([[[lab[0] * 255 / 100, lab[1] + 128, lab[2] + 128]]], np.float32).round().clip(0, 255)
    return [int(v) for v in cv2.cvtColor(px.astype(np.uint8), cv2.COLOR_LAB2RGB)[0, 0]]


def sample_frames(n: int, count: int) -> List[int]:
    """*count* indices spread evenly over *n* frames, the first and the last among them."""
    if n <= count:
        return list(range(n))
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def sure_pixels(rgb: np.ndarray, sky: np.ndarray, covered: np.ndarray, sure: float = 40, smooth: float = 4.0,
                every: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """(Lab of the sure sky not *covered* yet, Lab of the sure not-sky), every *every* px. Sure sky is also smooth
    (gray's 7x7 standard deviation under *smooth*): the sky model paints over sparse tree tops, and the sky seen
    between their twigs is a darker, mixed blue. The image's border counts as neither (a fisheye's dark rim is
    outside the mask but not tree)."""
    m = sky.astype(bool)
    inside = cv2.distanceTransform(np.pad(m, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    outside = cv2.distanceTransform(np.pad(~m, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    h, w = m.shape
    yy, xx = np.ogrid[:h, :w]
    circle = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2  # off the lens rim
    gray = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (7, 7))
    sd = np.sqrt(np.maximum(cv2.blur(gray * gray, (7, 7)) - mean * mean, 0))
    lab = _lab(rgb)[::every, ::every]
    s = ((inside > sure) & ~covered.astype(bool) & (sd < smooth))[::every, ::every]
    t = ((outside > sure) & circle)[::every, ::every]
    return lab[s], lab[t]


def pick_blues(frames: Iterable[Tuple[np.ndarray, np.ndarray]], tolerance: float, chroma: float = 30.0,
               share: float = 0.05, most: int = 8, tree_hit: float = 0.001) -> Tuple[List[List[int]], dict]:
    """(RGB colors to add, what was found). *frames*: (Lab of the sure sky not covered yet, Lab of the sure
    not-sky) per frame (:func:`sure_pixels`); *tolerance*: the preset's color tolerance (Lab)."""
    frames = list(frames)
    skies, trees = zip(*frames) if frames else ((), ())
    sky = np.concatenate(skies) if skies else np.zeros((0, 3), np.float32)
    tree = np.concatenate(trees) if trees else np.zeros((0, 3), np.float32)
    blue = sky[(np.hypot(sky[:, 1], sky[:, 2]) >= chroma) & (sky[:, 2] < 0)]
    rest, picked, tried = blue, [], []
    t2 = float(tolerance) ** 2
    for _ in range(most):
        if len(rest) < 50:
            break
        keys, inv, count = np.unique(np.round(rest / 3), axis=0, return_inverse=True, return_counts=True)
        c = rest[inv.ravel() == count.argmax()].mean(0)  # the most common blue (3 Lab bins)
        near = ((rest - c) ** 2).sum(1) <= t2
        if near.sum() < share * len(blue):  # the small ones were the sky between twigs, mixed darker (0022 00585)
            break
        hit = float((((tree - c) ** 2).sum(1) <= t2).mean()) if len(tree) else 0.0
        rgb = _to_rgb(c)
        tried.append({"rgb": rgb, "lab": [round(float(v), 1) for v in c], "share": round(near.sum() / len(blue), 4),
                      "tree_hit": round(hit, 5), "used": hit <= tree_hit})
        if hit <= tree_hit:
            picked.append(rgb)
        rest = rest[~near]
    return picked, {"sure_sky": int(len(sky)), "blue": int(len(blue)),
                    "left": round(len(rest) / len(blue), 4) if len(blue) else 0.0, "colors": tried}
