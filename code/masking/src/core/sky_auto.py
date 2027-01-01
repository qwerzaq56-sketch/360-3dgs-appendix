"""By Color's brightness threshold and sky colors picked per dataset from its own frames (p167, ``--auto-rules``).

A preset's By Color settings come from the scene they were picked in (0022's pale, cloudy sky: ``bright 205`` and
8 colors). Here a few frames spread over the dataset give them, nothing taken from the preset but its band and
action. When unsure, a pixel stays tree: the SAM2 step after By Color only adds sky, so sky left out is found again
but sky over the tree tops stays.

Where By Color acts: the band 30 px either side of the sky model's full-resolution edge, in the lens circle.

* Brightness: lower T from 250 in 5s. Each step's new band pixels: the share on the model's sky side. It rises while
  the sky's clouds come in and falls once the tree's highlights do: past the peak T keeps going down while the share
  stays within *drop* of it. Then up again while more than *flat_hit* of the flat sure not-sky (a wall, a road: far
  outside the mask, smooth) is at or over T.
* Colors, one at a time: the most common color (3 Lab bins) of the sure sky (far inside, smooth) not taken yet. Its
  tolerance by its own curve: a *rim* pixel is a new band pixel with an 8-neighbor not taken that is 20+ gray darker
  (a leaf beside it). The rim share of what tolerance 4 takes is the base: over *base_max* the color is left out
  (mixed: 0022's tree-top blue-gray). Otherwise widened 5..*tol_max* while each step's rim share stays within *rise*
  of the base; then narrowed while more than *tree_hit* of the sure not-sky is within it (under 3: left out: a
  building's blue-gray, the sea). Until less than *share* of the sure sky is left out.

No hue is assumed: a sunset sky's colors are picked the same way.

Measured: see the workflow site's skyblue.html (brightness 205 on 0022, the hand-picked value; 200 on 0015, where a
wall raised the curve's 195).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from src.core.sky_blue import _to_rgb

SKY_AUTO = {"frames": 12, "band": 30, "sure": 40, "smooth": 4.0, "every": 4, "drop": 0.02, "flat_hit": 0.005,
            "base_max": 0.2, "rise": 0.04, "tree_hit": 0.001, "share": 0.02, "tol_max": 10, "most": 20}
_K3 = np.ones((3, 3), np.uint8)


def _dist(m: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(np.pad(m, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]


def _lab(rgb: np.ndarray) -> np.ndarray:
    """L* 0-100, a*, b* around 0 (OpenCV's 8-bit Lab, as By Color measures it)."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def _near(lab: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.sqrt(((lab - c) ** 2).sum(-1))


def _split(lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lab pixels (N x 3) as three arrays, so :func:`_near_split` reads each once."""
    return tuple(np.ascontiguousarray(lab[:, i]) for i in range(3))


def _near_split(ch, c: np.ndarray) -> np.ndarray:
    """:func:`_near` of :func:`_split` pixels: the same values (the same float32 sums, in the same order), faster."""
    return np.sqrt((ch[0] - c[0]) ** 2 + (ch[1] - c[1]) ** 2 + (ch[2] - c[2]) ** 2)


def _most_common(lab: np.ndarray) -> np.ndarray:
    """The mean of the most common color of *lab* (N x 3) in 3 Lab bins; a tie: the lowest bin (L*, a*, b*), as
    ``np.unique(axis=0)`` gave it before p200, counted here by one integer per bin."""
    q = np.round(lab / 3).astype(np.int64) + 64  # L* 0-34, a* b* -43-43: 0-127 each
    key = (q[:, 0] * 128 + q[:, 1]) * 128 + q[:, 2]
    return lab[key == np.bincount(key).argmax()].mean(0)


def frame_data(rgb: np.ndarray, sky: np.ndarray, band: int = 30, sure: float = 40, smooth: float = 4.0,
               every: int = 4) -> dict:
    """What the rules need of one frame (*sky*: the sky model's full-resolution mask): the band and the pixels
    beside it, cropped, at full resolution; every *every*-th pixel of the sure sky, the sure not-sky (far outside,
    in the circle) and the flat not-sky."""
    sky = sky.astype(bool)
    din, dout = _dist(sky), _dist(~sky)
    h, w = sky.shape
    yy, xx = np.ogrid[:h, :w]
    circle = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2  # off the lens rim
    gray = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY)
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (7, 7))
    flat = np.sqrt(np.maximum(cv2.blur(g * g, (7, 7)) - mean * mean, 0)) < smooth
    far_out = (dout > sure) & circle
    sure_sky = (din > sure) & flat
    in_band = ((din <= band) & sky | (dout <= band) & ~sky) & circle
    ys, xs = np.nonzero(cv2.dilate(in_band.astype(np.uint8), _K3))
    y0, y1, x0, x1 = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else (0, 0, 0, 0)
    lab = _lab(rgb)
    return {"gray": gray[y0:y1, x0:x1], "side": sky[y0:y1, x0:x1], "band": in_band[y0:y1, x0:x1],
            "lab": lab[y0:y1, x0:x1], "sky_lab": lab[sure_sky][::every], "sky_gray": gray[sure_sky][::every],
            "tree_lab": lab[far_out][::every], "flat_gray": gray[far_out & flat][::every]}


def pick_brightness(frames: Sequence[dict], drop: float = 0.02, flat_hit: float = 0.005) -> Tuple[int, dict]:
    """(T: By Color's brightness range is [T, 255], what was measured)."""
    steps = list(range(250, 149, -5))
    share = []
    for t in steps:
        n = s = 0
        for f in frames:
            new = f["band"] & (f["gray"] >= t) & (f["gray"] < t + 5)
            n += int(new.sum())
            s += int((new & f["side"]).sum())
        share.append(s / n if n else 0.0)
    peak = k = int(np.argmax(share))
    while k + 1 < len(steps) and share[k + 1] >= share[peak] - drop:
        k += 1
    knee = t = steps[k]
    n_flat = sum(len(f["flat_gray"]) for f in frames)

    def flat_at(t):
        return sum(int((f["flat_gray"] >= t).sum()) for f in frames) / n_flat if n_flat else 0.0

    while t < 255 and flat_at(t) > flat_hit:
        t += 5
    t = min(t, 255)
    return t, {"curve": {s: round(v, 3) for s, v in zip(steps, share)}, "peak": steps[peak], "knee": knee,
               "flat_over": round(flat_at(t), 4)}


class Stopped(Exception):
    """The caller's *cancelled* said stop while the colors were being picked."""


def _rim_prep(f: dict) -> dict:
    """What :func:`pick_colors` measures, cut down to the band and its 8-neighbors (p200): the rest of the crop is
    never read. *nb*: each band pixel's 3x3 neighborhood as indices into those pixels (one past the end: outside
    the crop, never the darkest, as with ``cv2.erode``'s border); *b*: the band pixels' indices."""
    band = f["band"]
    h, w = band.shape
    near = cv2.dilate(band.astype(np.uint8), _K3).astype(bool) if band.size else band
    pidx = np.flatnonzero(near)
    pos = np.full(h * w + 1, len(pidx), np.int64)  # the last slot: outside
    pos[pidx] = np.arange(len(pidx))
    by, bx = np.nonzero(band)
    nb = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = by + dy, bx + dx
            inside = (y >= 0) & (y < h) & (x >= 0) & (x < w)
            nb.append(pos[np.where(inside, y * w + x, h * w)])
    gray = f["gray"].ravel()[pidx]
    b = pos[by * w + bx]
    return {"lab": _split(f["lab"].reshape(-1, 3)[pidx]), "gray": gray, "nb": np.stack(nb), "b": b,
            "b_gray": gray[b].astype(np.int16)}


def pick_colors(frames: Sequence[dict], t: int, base_max: float = 0.2, rise: float = 0.04, tree_hit: float = 0.001,
                share: float = 0.02, tol_max: int = 10, most: int = 20, progress=None,
                cancelled=None) -> Tuple[List[List[int]], List[int], dict]:
    """(RGB colors, a tolerance each, what was tried); brightness [*t*, 255] is taken first. *progress(i, most)*
    after each color tried, *cancelled()* asked before each (True: :class:`Stopped` is raised). The distances are
    measured on the band and its 8-neighbors only, the rest of the crop never counts (p200: the same colors,
    faster)."""
    rims = [_rim_prep(f) for f in frames]
    sky_ch = [_split(f["sky_lab"]) for f in frames]
    tree_ch = [_split(f["tree_lab"]) for f in frames]
    for f, p in zip(frames, rims):
        p["A"] = p["gray"] >= t
        f["sky_A"] = f["sky_gray"] >= t
        f["sky_tried"] = np.zeros_like(f["sky_A"])
    n_sky = sum(len(f["sky_lab"]) for f in frames)
    n_tree = sum(len(f["tree_lab"]) for f in frames)

    def left():
        return sum(int((~f["sky_A"] & ~f["sky_tried"]).sum()) for f in frames)

    colors, tols, tried = [], [], []
    for i in range(most):
        if cancelled is not None and cancelled():
            raise Stopped
        if not n_sky or left() < share * n_sky:
            break
        rest = np.concatenate([f["sky_lab"][~f["sky_A"] & ~f["sky_tried"]] for f in frames])
        if len(rest) < 50:
            break
        c = _most_common(rest)  # the most common color left (3 Lab bins)
        d = [_near_split(p["lab"], c) for p in rims]
        d_tree = [_near_split(ch, c) for ch in tree_ch]

        def rim_share(lo, hi):
            n = r = 0
            for p, dp in zip(rims, d):
                db = dp[p["b"]]
                new = (db <= hi) & (db > lo) & ~p["A"][p["b"]]
                if not new.any():
                    continue
                around = np.append(np.where(p["A"] | (dp <= hi), 255, p["gray"]).astype(np.uint8), np.uint8(255))
                darkest = around[p["nb"][:, new]].min(0).astype(np.int16)  # the darkest neighbor not taken
                n += int(new.sum())
                r += int((darkest < p["b_gray"][new] - 20).sum())
            return (r / n if n else 0.0), n

        def tree_at(tol):
            return sum(int((dt <= tol).sum()) for dt in d_tree) / n_tree if n_tree else 0.0

        base, _ = rim_share(-1, 4)
        tol, why = 4, ""
        if base > base_max:
            tol, why = 0, "mixed"
        else:
            while tol < tol_max:
                r, n = rim_share(tol, tol + 1)
                if n and r > base + rise:
                    break
                tol += 1
        while tol >= 3 and tree_at(tol) > tree_hit:
            tol -= 1
            why = why or "tree"
        used = tol >= 3
        rgb = _to_rgb(c)
        tried.append({"rgb": rgb, "lab": [round(float(v), 1) for v in c], "rim": round(base, 3), "tol": tol,
                      "tree_hit": round(tree_at(max(tol, 3)), 5), "used": used, "why": why})
        for f, p, dp, ch in zip(frames, rims, d, sky_ch):
            ds = _near_split(ch, c)
            if used:
                p["A"] |= dp <= tol
                f["sky_A"] |= ds <= tol
            f["sky_tried"] |= ds <= max(tol, 4)
        if used:
            colors.append(rgb)
            tols.append(tol)
        if progress is not None:
            progress(i + 1, most)
    return colors, tols, {"colors": tried, "left": round(left() / n_sky, 4) if n_sky else 0.0}


def auto_color(color: dict, frames: Sequence[dict], k: dict = SKY_AUTO, progress=None,
               cancelled=None) -> Tuple[dict, dict]:
    """(*color*, a By Color preset, with its brightness range and colors from *frames*, what was found).
    *progress* and *cancelled*: see :func:`pick_colors`."""
    t, bright = pick_brightness(frames, k["drop"], k["flat_hit"])
    colors, tols, found = pick_colors(frames, t, k["base_max"], k["rise"], k["tree_hit"], k["share"], k["tol_max"],
                                      k["most"], progress, cancelled)
    out = dict(color, bright_use=True, bright_range=[t, 255], color_samples=colors, color_tols=tols,
               color_tol=max(tols) if tols else color.get("color_tol", 7), color_use=bool(colors),
               color_samples_out=[], color_not=False, bright_not=False, range_join="or")
    return out, {"brightness": t, **bright, **found}
