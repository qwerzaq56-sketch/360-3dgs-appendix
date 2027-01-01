"""Which pieces of the people masks move, from the SfM poses (plan dynmask.html D2 / D3; CPU, no model).

SfM ran with the people masked, so it has no points on them: only its poses and cameras are borrowed. Each
frame is matched again (SIFT) to its neighbours of the same camera folder, and every piece of its people mask
judged from those matches:

- Epipolar error: a still point's ray in frame b crosses the epipolar line of its ray in frame a, a moving one
  leaves it. The background around the piece (a ring, outside the people) gives that place's noise and depth;
  a pair is *informative* when it could see a motion as slow as ``V_MIN`` of the camera's speed.
- Ground bound: walking the camera's way stays on the epipolar line. The ray through the piece's lowest pixel
  meets the frame's ground plane (fitted to the SfM points below the camera) at distance L, and a thing on the
  ground can be no farther than that: seen farther along the line (``along`` < ``ALONG_MOVING``), it moves.

Labels: ``moving``, ``static`` (sure: the mask can let it go), ``static_plane`` (no ground bound to rule out
walking along), ``unknown``. Only ``static`` pieces are taken out of the mask; on 0015 (522 frames) none of the
people were, 2 of the about 17 poles were. Three views do not help (constant speed on a line looks like a still
point farther away), and the background behind a piece is no bound (a wall in front of it sits in the ring).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.colmap import Camera, read_cameras_full
from src.core.colmap_model import POINT2D, TRACK
from src.core.reproject import FISHEYES, qvec_to_rotmat, source_projection

GAPS = (1, 2)  # neighbours matched: the next and the one after, both sides
WORK_SIDE = 1920  # SIFT on frames scaled to this longer side (0015: 3840 at 0.5)
FEATURES = 8000
RATIO = 0.75  # Lowe's ratio test
V_MIN = 0.3  # a pair is informative when it sees motion this slow (share of the camera's speed)
MIN_MATCHES = 3  # of a piece in a pair
STATIC_MATCHES = 8  # informative (and ground-bound) matches a piece needs to be static
OVER_MOVING, OVER_STATIC = 0.5, 0.2  # share of a piece's matches over the ring's noise
ALONG_MOVING, ALONG_STATIC = 0.85, 1.2  # place on the epipolar line / the ground bound's place
FAR_DECIDE = 4.0  # the ground bound's place must be this many ring errors from infinity
REF_SIDE = 3840  # the px below are of a frame this wide, scaled to the frame
RING_PX, FOOT_PX, EDGE_PX = 200, 240, 10
PHOTOGRAPHER_SHARE = 0.02  # a piece on the bottom edge and over this share of the frame: the photographer


@dataclass
class Pose:
    camera: int
    r: np.ndarray  # world -> camera
    t: np.ndarray


def read_poses(images_bin: Path) -> Tuple[Dict[str, Pose], Dict[str, np.ndarray]]:
    """images.bin -> ({name: pose}, {name: ids of the 3D points it sees})."""
    poses, seen = {}, {}
    with open(images_bin, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            f.read(4)
            qt = struct.unpack("<7d", f.read(56))
            (cid,) = struct.unpack("<i", f.read(4))
            name = bytearray()
            while (c := f.read(1)) not in (b"\0", b""):
                name += c
            (npts,) = struct.unpack("<Q", f.read(8))
            pts = np.frombuffer(f.read(POINT2D.itemsize * npts), dtype=POINT2D)
            key = name.decode("utf-8")
            poses[key] = Pose(cid, qvec_to_rotmat(qt[:4]), np.array(qt[4:]))
            seen[key] = pts["id"][pts["id"] >= 0]
    return poses, seen


def read_xyz(points_bin: Path) -> Dict[int, np.ndarray]:
    head = struct.Struct("<Q3d3BdQ")
    pts = {}
    with open(points_bin, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            v = head.unpack(f.read(head.size))
            pts[v[0]] = np.array(v[1:4])
            f.seek(TRACK.itemsize * v[8], 1)
    return pts


def bearings(cam: Camera, px: np.ndarray) -> np.ndarray:
    """Pixels (N, 2) -> unit rays in the camera frame: *cam*'s projection (src/core/reproject.py) inverted by
    Newton steps on its undistorted coordinates (pinhole: x / z, fisheye: the equidistant point)."""
    px = np.asarray(px, float).reshape(-1, 2)
    if cam.model == "EQUIRECTANGULAR":
        w, h = cam.params[0], cam.params[1]
        th = (px[:, 0] / w - 0.5) * 2 * np.pi
        ph = (0.5 - px[:, 1] / h) * np.pi
        return np.stack([np.cos(ph) * np.sin(th), -np.sin(ph), np.cos(ph) * np.cos(th)], 1)
    project = source_projection(cam)
    if project is None:
        raise ValueError(f"camera model {cam.model} is not supported")
    fish = cam.model in FISHEYES

    def ray(u, v):
        if fish:
            th = np.hypot(u, v)
            s = np.where(th > 1e-9, np.sin(th) / np.maximum(th, 1e-9), 1.0)
            return np.stack([u * s, v * s, np.cos(th)], -1)
        r = np.stack([u, v, np.ones_like(u)], -1)
        return r / np.linalg.norm(r, axis=-1, keepdims=True)

    def pix(u, v):
        x, y, _ok = project(cam, ray(u, v))
        return np.stack([x, y], -1)

    f = float(cam.params[0])
    u, v = (px[:, 0] - cam.width / 2) / f, (px[:, 1] - cam.height / 2) / f
    eps = 1e-6
    for _ in range(30):
        p0 = pix(u, v)
        r = px - p0
        if np.abs(r).max(initial=0) < 1e-4:
            break
        ju, jv = (pix(u + eps, v) - p0) / eps, (pix(u, v + eps) - p0) / eps
        det = ju[:, 0] * jv[:, 1] - jv[:, 0] * ju[:, 1]
        det = np.where(np.abs(det) > 1e-12, det, 1e-12)
        u = u + (r[:, 0] * jv[:, 1] - jv[:, 0] * r[:, 1]) / det
        v = v + (ju[:, 0] * r[:, 1] - r[:, 0] * ju[:, 1]) / det
    return ray(u, v)


def ground_plane(points: np.ndarray, rng: np.random.Generator) -> Optional[Tuple[np.ndarray, float]]:
    """The ground among *points* (camera frame, y down): RANSAC over the nearer 60 % below the camera, a plane
    within 30 deg of level, then fitted again to its inliers (the inlier refit and a fixed seed keep a walker
    from turning static by luck). (n, d) with n . X = d, d > 0; None when there is none."""
    if len(points) == 0:
        return None
    r = np.linalg.norm(points, axis=1)
    p = points[(points[:, 1] > 0) & (r < np.percentile(r, 60))]
    if len(p) < 30:
        return None
    best, inliers = 0, None
    for _ in range(1000):
        q = p[rng.choice(len(p), 3, replace=False)]
        nv = np.cross(q[1] - q[0], q[2] - q[0])
        ln = np.linalg.norm(nv)
        if ln < 1e-12:
            continue
        nv = nv / ln
        if abs(nv[1]) < 0.85:
            continue
        d = nv @ q[0]
        if d < 0:
            nv, d = -nv, -d
        inl = np.abs(p @ nv - d) < 0.03 * d
        if inl.sum() > best:
            best, inliers = int(inl.sum()), inl
    if best < 20:
        return None
    q = p[inliers]
    c0 = q.mean(0)
    nv = np.linalg.svd(q - c0)[2][2]
    d = float(nv @ c0)
    return (-nv, -d) if d < 0 else (nv, d)


def _depth(ra: np.ndarray, rb_a: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """Depth along the unit rays *ra* of the midpoint triangulation with rays *rb_a* (a's frame) from *cb*."""
    d = (ra * rb_a).sum(1)
    e, f = ra @ cb, rb_a @ cb
    return (e - d * f) / np.maximum(1 - d * d, 1e-12)


def pieces(person: np.ndarray) -> Tuple[np.ndarray, Dict[int, Tuple[float, List[int]]]]:
    """Labels of the connected pieces of *person* (True = a person) and {piece: (share of the frame, bbox)}."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(person.astype(np.uint8))
    return lab, {c: (float(st[c, 4]) / person.size,
                     [int(st[c, 0]), int(st[c, 1]), int(st[c, 0] + st[c, 2] - 1), int(st[c, 1] + st[c, 3] - 1)])
                 for c in range(1, n)}


def is_photographer(share: float, bbox: Sequence[int], height: int, k: float) -> bool:
    return bbox[3] >= height - 1 - EDGE_PX * k and share > PHOTOGRAPHER_SHARE


class Judge:
    """The pieces of each frame's people mask, judged against its neighbours.

    *frames*: the keys (``cam0/00006.jpg``) in order, as images.bin names them; *read_image*(key) -> grey uint8,
    *read_person*(key) -> bool (True = a person), *read_keep*(key) -> bool or None (where features may be
    looked for and background taken: the SfM lens mask)."""

    def __init__(self, cameras: Dict[int, Camera], poses: Dict[str, Pose], seen: Dict[str, np.ndarray],
                 xyz: Dict[int, np.ndarray], frames: Sequence[str], read_image: Callable, read_person: Callable,
                 read_keep: Callable = lambda key: None, gaps: Sequence[int] = GAPS, work_side: int = WORK_SIDE,
                 features: int = FEATURES):
        self.cameras, self.poses, self.seen, self.xyz = cameras, poses, seen, xyz
        self.read_image, self.read_person, self.read_keep = read_image, read_person, read_keep
        self.gaps, self.work_side = tuple(gaps), work_side
        self.sift = cv2.SIFT_create(nfeatures=features)
        self.matcher = cv2.BFMatcher()
        self.order: Dict[str, List[str]] = {}
        for k in frames:
            if k in poses:
                self.order.setdefault(k.rsplit("/", 1)[0] if "/" in k else "", []).append(k)
        self._feats: Dict[str, tuple] = {}
        self._planes: Dict[str, object] = {}
        self.info: Dict[str, Dict[int, Tuple[float, List[int]]]] = {}

    def neighbours(self, key: str) -> List[str]:
        ks = self.order.get(key.rsplit("/", 1)[0] if "/" in key else "", [])
        if key not in ks:
            return []
        i = ks.index(key)
        return [ks[j] for g in self.gaps for j in (i - g, i + g) if 0 <= j < len(ks)]

    def plane(self, key: str):
        if key not in self._planes:
            pose = self.poses[key]
            x = np.array([self.xyz[i] for i in self.seen.get(key, ()) if i in self.xyz]).reshape(-1, 3)
            self._planes[key] = ground_plane((pose.r @ x.T).T + pose.t,
                                             np.random.default_rng(sum(map(ord, key)))) if len(x) else None
        return self._planes[key]

    def features(self, key: str):
        """(xy, descriptors, piece of each, inside the keep mask of each) of a frame, the last 8 kept."""
        if key in self._feats:
            return self._feats[key]
        img = self.read_image(key)
        person = self.read_person(key)
        if person.shape != img.shape:
            person = cv2.resize(person.astype(np.uint8), img.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        keep = self.read_keep(key)
        if keep is None:
            keep = np.ones(img.shape, bool)
        elif keep.shape != img.shape:
            keep = cv2.resize(keep.astype(np.uint8), img.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        s = min(1.0, self.work_side / max(img.shape))
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        look = cv2.resize((keep | person).astype(np.uint8) * 255, small.shape[::-1], interpolation=cv2.INTER_NEAREST)
        kp, des = self.sift.detectAndCompute(small, look)
        xy = np.array([k.pt for k in kp], float).reshape(-1, 2) / s
        lab, self.info[key] = pieces(person)
        xi = np.clip(xy.astype(int), 0, [img.shape[1] - 1, img.shape[0] - 1])
        self._feats[key] = (xy, des, lab[xi[:, 1], xi[:, 0]], keep[xi[:, 1], xi[:, 0]], img.shape)
        if len(self._feats) > 8:
            self._feats.pop(next(iter(self._feats)))
        return self._feats[key]

    def frame(self, key: str) -> List[dict]:
        """One dict a piece of frame *key*'s people mask (numbered as :func:`pieces` numbers them): its label
        and why. A frame without a pose gets none."""
        if key not in self.poses:
            return []
        xa, da, la, ina, shape = self.features(key)
        k = max(shape) / REF_SIDE
        rec: Dict[int, List[dict]] = {}
        pa = self.poses[key]
        ca = self.cameras[pa.camera]
        for b in self.neighbours(key) if (la > 0).any() else ():
            xb, db, _, _, _ = self.features(b)
            if da is None or db is None or len(da) < 2 or len(db) < 2:
                continue
            ms = [m[0] for m in self.matcher.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
            if not ms:
                continue
            ia = np.array([m.queryIdx for m in ms])
            ib = np.array([m.trainIdx for m in ms])
            pb = self.poses[b]
            rab = pb.r @ pa.r.T
            tab = pb.t - rab @ pa.t
            base = float(np.linalg.norm(tab))
            if base < 1e-9:
                continue
            ba = bearings(ca, xa[ia])
            bb = bearings(self.cameras[pb.camera], xb[ib])
            nrm = np.cross(tab, (rab @ ba.T).T)
            err = np.arcsin(np.clip(np.abs((bb * nrm).sum(1)) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12), 0, 1))
            s = _depth(ba, (rab.T @ bb.T).T, -rab.T @ tab)
            lab_a, p = la[ia], xa[ia]
            bgm = (lab_a == 0) & ina[ia]
            if bgm.sum() <= 50:
                continue
            gnoise = float(np.percentile(err[bgm], 95))
            for c in np.unique(lab_a[lab_a > 0]):
                m = lab_a == c
                if m.sum() < MIN_MATCHES:
                    continue
                x0, y0, x1, y1 = self.info[key][c][1]
                w, h = x1 - x0, y1 - y0
                rx, ry = max(w / 2, RING_PX * k), max(h / 2, RING_PX * k)
                ring = bgm & (p[:, 0] > x0 - rx) & (p[:, 0] < x1 + rx) & (p[:, 1] > y0 - ry) & (p[:, 1] < y1 + ry)
                # the ring's noise, held to 0.5-3x the frame's (a few bad matches in it)
                noise = float(np.clip(np.percentile(err[ring], 90), 0.5 * gnoise, 3 * gnoise)) if ring.sum() >= 15 else gnoise
                zr = s[ring & (s > 0)]
                vmin = noise * float(np.median(zr)) / base if len(zr) >= 10 else np.inf
                rmed = float(np.median(err[ring])) if ring.sum() >= 15 else noise / 3
                along, far_ok, t_far = None, False, None
                pl = self.plane(key)
                if pl is not None:
                    foot = bearings(ca, np.array([[(x0 + x1) / 2, y1]], float))[0]
                    den = float(pl[0] @ foot)
                    if den > 1e-3:
                        far = pl[1] / den  # no farther than where the lowest pixel's ray meets the ground
                        pinf = (rab @ ba[m].T).T
                        pf = (rab @ (ba[m] * far).T).T + tab
                        pf = pf / np.linalg.norm(pf, axis=1, keepdims=True)
                        u = pf - pinf
                        un = np.linalg.norm(u, axis=1)
                        u = u / np.maximum(un, 1e-12)[:, None]
                        t_far = float(np.median(un))
                        if t_far > 0:
                            along = float(np.median(((bb[m] - pinf) * u).sum(1)) / t_far)
                            far_ok = t_far > FAR_DECIDE * rmed
                rec.setdefault(int(c), []).append({
                    "b": b, "n": int(m.sum()), "noise_deg": round(float(np.degrees(noise)), 3),
                    "over": round(float((err[m] > noise).mean()), 3),
                    "err_med_deg": round(float(np.degrees(np.median(err[m]))), 3),
                    "vmin": round(vmin, 3) if np.isfinite(vmin) else None,
                    "along": round(along, 3) if along is not None else None, "far_ok": bool(far_ok and along is not None)})
        out = []
        for c, (share, bbox) in sorted(self.info[key].items()):
            out.append(dict(piece=c, share=round(share, 5), bbox=bbox, **verdict(rec.get(c, []))))
        return out


def verdict(pairs: List[dict]) -> dict:
    """A piece's label from its pairs (:meth:`Judge.frame`'s dicts)."""
    inf = [r for r in pairs if r["vmin"] is not None and r["vmin"] < V_MIN]
    over = float(np.median([r["over"] for r in inf])) if inf else None
    far = [r for r in pairs if r["far_ok"]]
    along = float(np.median([r["along"] for r in far])) if far else None
    if (over is not None and over >= OVER_MOVING) or (along is not None and along < ALONG_MOVING):
        label = "moving"
    elif inf and sum(r["n"] for r in inf) >= STATIC_MATCHES and over <= OVER_STATIC:
        if along is None:
            label = "static_plane"
        elif along >= ALONG_STATIC and sum(r["n"] for r in far) >= STATIC_MATCHES:
            label = "static"
        else:
            label = "unknown"
    else:
        label = "unknown"
    return {"label": label, "pairs": len(pairs), "informative": len(inf),
            "over": None if over is None else round(over, 3), "along": None if along is None else round(along, 3),
            "matches": sum(r["n"] for r in pairs)}
