"""A 360 panorama's nadir seen straight down (p245).

In an equirectangular frame the photographer's hand and arm under the camera are stretched along the bottom rows,
and SAM3 does not see them there. A pinhole looking straight down shows the same pixels as an ordinary photo
(with a selfie stick held up: the photographer from above), where SAM3 finds the person; the mask goes back to the
bottom *band* % of the frame, and only what was found is masked there, the ground beside it kept."""

from functools import lru_cache
from typing import Tuple

import cv2
import numpy as np

FOV = 150.0  # degrees across the down view (p287: an equidistant fisheye): it reaches 41.7 % up a panorama
FOV_RANGE = (60.0, 180.0)  # p291: 16.7 to 50 % of a panorama's height


def is_panorama(shape) -> bool:
    """A 2:1 frame (an equirectangular panorama)."""
    h, w = shape[:2]
    return abs(w - 2 * h) <= 2


@lru_cache(maxsize=4)
def _down_maps(h: int, w: int, size: int, fov: float) -> Tuple[np.ndarray, np.ndarray]:
    """Equirect (h, w) -> a size x size equidistant fisheye looking down (p287: every pixel the same angle, where
    a 150 degree pinhole crushed the feet under the camera and stretched its edges 15 times): where each view pixel
    samples the frame."""
    f = (size / 2) / np.radians(fov / 2)
    u, v = np.meshgrid(np.arange(size) - size / 2 + 0.5, np.arange(size) - size / 2 + 0.5)
    lon = np.arctan2(u, v)
    lat = np.hypot(u, v) / f - np.pi / 2
    return (((lon / (2 * np.pi) + 0.5) * w - 0.5).astype(np.float32),
            ((0.5 - lat / np.pi) * h - 0.5).astype(np.float32))


@lru_cache(maxsize=4)
def _back_maps(h: int, w: int, top: int, size: int, fov: float) -> Tuple[np.ndarray, np.ndarray]:
    """Equirect rows top..h -> where they are in the down view."""
    f = (size / 2) / np.radians(fov / 2)
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(top, h) + 0.5)
    lon = (xs / w - 0.5) * 2 * np.pi
    lat = (0.5 - ys / h) * np.pi
    r = f * (lat + np.pi / 2)  # distance from the view's centre
    return ((r * np.sin(lon) + size / 2 - 0.5).astype(np.float32),
            (r * np.cos(lon) + size / 2 - 0.5).astype(np.float32))


def down_view(rgb: np.ndarray, size: int, fov: float = FOV) -> np.ndarray:
    """The panorama *rgb* seen straight down, size x size."""
    mx, my = _down_maps(rgb.shape[0], rgb.shape[1], size, fov)
    return cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def band_from_view(mask: np.ndarray, shape, band: float, fov: float = FOV) -> np.ndarray:
    """A down-view *mask* put back into a panorama of *shape*: its bottom *band* % only, False above."""
    h, w = shape[:2]
    top = int(round(h * (1 - band / 100)))
    out = np.zeros((h, w), bool)
    if top < h:
        bu, bv = _back_maps(h, w, top, mask.shape[0], fov)
        out[top:] = cv2.remap(mask.astype(np.uint8), bu, bv, cv2.INTER_NEAREST, borderValue=0) > 0
    return out


def seam_pad(rgb: np.ndarray, share: float = 0.25) -> np.ndarray:
    """p286: the panorama with its first *share* of the width copied after its right edge (0 and 360 degrees are
    the same direction), so a person crossing the seam is one piece for SAM3."""
    return np.concatenate([rgb, rgb[:, :int(rgb.shape[1] * share)]], axis=1)


def seam_fold(dets, w: int):
    """Detections on a seam_pad image back to width *w*: the copied strip ORed onto the left edge, a detection
    that is a copy of one already kept (IoU > 0.5, same label) dropped."""
    from src.core.project import Detection, mask_box
    out = []
    for d in dets:
        m = d.mask[:, :w].copy()
        m[:, :d.mask.shape[1] - w] |= d.mask[:, w:]
        if not any(o.label == d.label and (o.mask & m).sum() > 0.5 * (o.mask | m).sum() for o in out):
            out.append(Detection(d.label, d.score, m, mask_box(m)))
    return out


def view_band(fov: float = FOV) -> float:
    """% of a panorama's height a down view of *fov* degrees sees from the bottom (fov / 2 of 180): 41.7 at 150."""
    return fov / 3.6
