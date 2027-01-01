"""Finding and propagating inside a region (R1–R3 of the folder-groups plan, p269).

The region is the boxes drawn for it (a bool mask on the working image), kept apart from the edit tools' Region
Box. R1: SAM3 candidates mostly outside it are dropped. R2: SAM2 sees only the region (+ a margin) cut out and
scaled up to its working size, and its masks go back to where they came from; outside the view nothing changes.
R3: on a 360 (2:1) frame the view is a pinhole looking at the region instead, so the seam and the stretched rows
near the poles look like an ordinary photo; the region may cross the seam (boxes at both ends).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.nadir import is_panorama
from src.core.reproject import view_rotation

PAD = 0.15  # the margin around the region, of its size each side (to be tuned on real data, plan 7)
INSIDE = 0.5  # R1: a candidate is kept when at least this share of its mask is inside the region
MIN_FOV, MAX_FOV = 30.0, 120.0  # R3: the pinhole's field of view (degrees), around the region + margin


def fit(mask: np.ndarray, shape) -> np.ndarray:
    """*mask* at *shape* (nearest)."""
    h, w = shape[:2]
    if mask.shape[:2] == (h, w):
        return mask
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def keep_inside(detections: Sequence, region: Optional[np.ndarray], share: float = INSIDE) -> List:
    """R1: the detections with at least *share* of their mask inside *region* (None: all of them)."""
    if region is None:
        return list(detections)
    out = []
    for d in detections:
        m = np.asarray(d.mask, bool)
        if m.any() and (m & fit(region, m.shape)).sum() >= share * m.sum():
            out.append(d)
    return out


@dataclass(frozen=True)
class Crop:
    """R2: the box (x0, y0, x1, y1) as fractions of the frame."""

    box: Tuple[float, float, float, float]

    def _px(self, shape) -> Tuple[int, int, int, int]:
        h, w = shape[:2]
        x0, y0, x1, y1 = self.box
        e = 1e-6  # fractions of whole pixels stay whole
        x0, y0 = int(np.floor(x0 * w + e)), int(np.floor(y0 * h + e))
        return x0, y0, max(x0 + 1, int(np.ceil(x1 * w - e))), max(y0 + 1, int(np.ceil(y1 * h - e)))

    def view(self, img: np.ndarray, side: int) -> np.ndarray:
        """The box of *img* (any resolution: the original's is sharper) scaled to *side* on its long side."""
        x0, y0, x1, y1 = self._px(img.shape)
        cut = img[y0:y1, x0:x1]
        s = side / max(cut.shape[:2])
        size = (max(1, round(cut.shape[1] * s)), max(1, round(cut.shape[0] * s)))
        if img.dtype == bool:
            return cv2.resize(cut.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        return cv2.resize(cut, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)

    def back(self, mask: np.ndarray, shape) -> np.ndarray:
        """A view *mask* put back into a frame of *shape* (False outside the box)."""
        x0, y0, x1, y1 = self._px(shape)
        out = np.zeros(shape[:2], bool)
        size = (x1 - x0, y1 - y0)  # by area, not nearest: nearest shifts edges a pixel
        small = size[0] * size[1] < mask.shape[0] * mask.shape[1]
        out[y0:y1, x0:x1] = cv2.resize(mask.astype(np.float32), size,
                                       interpolation=cv2.INTER_AREA if small else cv2.INTER_LINEAR) > 0.5
        return out

    def cover(self, shape) -> np.ndarray:
        return self.back(np.ones((1, 1), bool), shape)


def rotation(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """:func:`view_rotation` turned *roll* degrees clockwise about its forward axis (rows: right, down, forward)."""
    r = view_rotation(yaw, pitch)
    if not roll:
        return r
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    return np.stack([c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2]])


def angles(r: np.ndarray) -> Tuple[float, float, float]:
    """(yaw, pitch, roll) of rotation *r*, :func:`rotation`'s inverse (straight up / down: yaw 0, roll takes it)."""
    fwd = r[2]
    pitch = np.degrees(np.arcsin(np.clip(-fwd[1], -1, 1)))
    yaw = np.degrees(np.arctan2(fwd[0], fwd[2])) if np.hypot(fwd[0], fwd[2]) > 1e-9 else 0.0
    b = view_rotation(yaw, pitch)
    roll = np.degrees(np.arctan2(r[0] @ b[1], r[0] @ b[0]))
    return float(yaw), float(pitch), float(roll)


def _focal(side: int, fov: float, fisheye: bool) -> float:
    half = np.radians(fov / 2)
    return (side / 2) / (half if fisheye else np.tan(half))  # fisheye: equidistant, r = f * angle


@lru_cache(maxsize=32)  # the view while it is turned, and the run's
def _view_maps(h: int, w: int, side: int, yaw: float, pitch: float, fov: float, roll: float = 0.0,
               fisheye: bool = False):
    """Equirect (h, w) -> a side x side pinhole (or fisheye): where each view pixel samples the frame."""
    f = _focal(side, fov, fisheye)
    u, v = np.meshgrid(np.arange(side) - side / 2 + 0.5, np.arange(side) - side / 2 + 0.5)
    if fisheye:
        r = np.hypot(u, v)
        a = np.minimum(r / f, np.pi)
        s = np.sin(a) / np.maximum(r, 1e-9)
        d = np.stack([u * s, v * s, np.cos(a)], -1)
    else:
        d = np.stack([u, v, np.full(u.shape, f)], -1)
    rays = d @ rotation(yaw, pitch, roll)  # view -> frame axes
    x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
    lon, lat = np.arctan2(x, z), np.arctan2(-y, np.hypot(x, z))
    return (((lon / (2 * np.pi) + 0.5) * w - 0.5).astype(np.float32),
            ((0.5 - lat / np.pi) * h - 0.5).astype(np.float32))


@lru_cache(maxsize=16)
def _back_maps(h: int, w: int, side: int, yaw: float, pitch: float, fov: float, roll: float = 0.0,
               fisheye: bool = False):
    """Equirect (h, w) -> where each frame pixel is in the view (and whether the view sees it)."""
    f = _focal(side, fov, fisheye)
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    lon, lat = (xs / w - 0.5) * 2 * np.pi, (0.5 - ys / h) * np.pi
    rays = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    d = rays @ rotation(yaw, pitch, roll).T  # frame -> view axes
    if fisheye:
        a = np.arccos(np.clip(d[..., 2], -1, 1))
        r = np.hypot(d[..., 0], d[..., 1])
        s = f * a / np.maximum(r, 1e-9)
        front = a < np.pi - 1e-6
        mx, my = s * d[..., 0] + side / 2 - 0.5, s * d[..., 1] + side / 2 - 0.5
    else:
        front = d[..., 2] > 1e-6
        z = np.where(front, d[..., 2], 1.0)
        mx, my = f * d[..., 0] / z + side / 2 - 0.5, f * d[..., 1] / z + side / 2 - 0.5
    seen = front & (mx > -0.5) & (mx < side - 0.5) & (my > -0.5) & (my < side - 0.5)
    return mx.astype(np.float32), my.astype(np.float32), seen


@dataclass(frozen=True)
class Pinhole:
    """R3: a square pinhole view of a 360 frame, turned *yaw* right and *pitch* up, *fov* degrees across.
    p272: also *roll* (clockwise) and a *fisheye* (equidistant) lens for views past what a pinhole can show."""

    yaw: float
    pitch: float
    fov: float
    roll: float = 0.0
    fisheye: bool = False

    def _args(self):
        return self.yaw, self.pitch, self.fov, self.roll, self.fisheye

    def rotation(self) -> np.ndarray:
        return rotation(self.yaw, self.pitch, self.roll)

    def view(self, img: np.ndarray, side: int) -> np.ndarray:
        mx, my = _view_maps(img.shape[0], img.shape[1], side, *self._args())
        if img.dtype == bool:
            return cv2.remap(img.view(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP).view(bool)  # no copies
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def back(self, mask: np.ndarray, shape) -> np.ndarray:
        mx, my, seen = _back_maps(shape[0], shape[1], mask.shape[0], *self._args())
        out = cv2.remap(mask.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
        return out & seen

    def cover(self, shape) -> np.ndarray:
        return _back_maps(shape[0], shape[1], 512, *self._args())[2]


# p271: a cube map of a 360 frame, 90° faces as (yaw, pitch); one is picked to propagate in
CUBE_FACES = {"Front": (0.0, 0.0), "Right": (90.0, 0.0), "Back": (180.0, 0.0), "Left": (-90.0, 0.0),
              "Up": (0.0, 90.0), "Down": (0.0, -90.0)}


def cube_face(name: str) -> Pinhole:
    yaw, pitch = CUBE_FACES[name]
    return Pinhole(yaw, pitch, 90.0)


def turned(face: str, yaw: float, pitch: float, fov: float, fisheye: bool = False, roll: float = 0.0) -> Pinhole:
    """p272: cube face *face* turned *yaw* right and *pitch* up as its own picture sees them (on Up / Down too:
    there up / down tilts toward the horizon and left / right sideways); the picture turned *roll* clockwise (p275)."""
    r = rotation(yaw, pitch, roll) @ view_rotation(*CUBE_FACES[face])
    y, p, roll = (round(a, 6) for a in angles(r))
    return Pinhole(y, p, float(fov), roll, fisheye)


def region_view(region: Optional[np.ndarray], pad: float = PAD):
    """The view SAM2 propagates in for *region* (a Crop, or on a 2:1 frame a Pinhole); None: no region."""
    if region is None or not region.any():
        return None
    h, w = region.shape
    ys, xs = np.nonzero(region)
    if not is_panorama(region.shape):
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        px, py = pad * (x1 - x0), pad * (y1 - y0)
        return Crop((max(0.0, (x0 - px) / w), max(0.0, (y0 - py) / h), min(1.0, (x1 + px) / w),
                     min(1.0, (y1 + py) / h)))
    cols = np.nonzero(region.any(0))[0]
    lon = (cols + 0.5) / w * 2 * np.pi - np.pi
    mid = np.arctan2(np.sin(lon).mean(), np.cos(lon).mean())  # a circular mean: a region across the seam
    half_w = np.abs(np.angle(np.exp(1j * (lon - mid)))).max() + np.pi / w
    lat = (0.5 - (ys + 0.5) / h) * np.pi
    pitch = (lat.max() + lat.min()) / 2
    half_h = (lat.max() - lat.min()) / 2 + np.pi / (2 * h)
    fov = np.degrees(2 * max(half_w * np.cos(pitch), half_h)) * (1 + 2 * pad)
    return Pinhole(float(np.degrees(mid)), float(np.degrees(pitch)), float(np.clip(fov, MIN_FOV, MAX_FOV)))
