"""깊이 시작점 (design note): extra starting points for the training from the 기하 맵 depths, 360 equirect, fisheye or pinhole frames (pinhole 10-28: untried on a training yet).

The depth maps are relative per frame, so each frame gets scale = median(SfM ray distance / map depth) over its own
SfM observations; then its pixels are cast back to 3D. floor = rays more than FLOOR_DEG under the camera's horizon,
walls = the rest, off the sky, no farther than that frame's SfM p90; then thinned to one point per voxel (VOXEL x the
camera height), and two checks against all frames:
sky (a point the frames near it see as sky more than SKY_MAX of the time goes) and colour (a depth point whose colour
the frames near it do not see, like a bag that rides with the camera, goes). 10-21: the floor came out sharp
(asphalt detail 0.01 -> 0.20); walls gave little either way.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import pointedit as pe

EQUIRECT = 17               # Spirula's camera model id for 360 equirect frames
FISHEYE = (5, 10)           # COLMAP OPENCV_FISHEYE, THIN_PRISM_FISHEYE (360-sky)
PINHOLE = (0, 1, 2, 3, 4)   # SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV (phone · camera video, 10-28 user)
PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12, 11: 16, EQUIRECT: 2}
FLOOR_DEG = 20              # camera +y is down: a ray more than this under the horizon is floor (the job's
                            # seed_floor_deg). design note (0015_P1): at 45 deg the floor came only a camera height
                            # wide and the road holes lay past it
VOXEL = 1 / 13              # one depth point per voxel of this x camera height: the frames pile up under the path
SEED_SHARE = 0.75           # all the starting points stay under this share of the training cap (room to move, 10-22)
OBS_Y = np.sin(np.radians(9))       # SfM points under the horizon set a frame's floor scale (pano: under 0.55 h)
FLOOR_STRIDE, WALL_STRIDE = 9, 8    # px between cast pixels, as design note (floor 9: 400,968 points on another scene)
SKY_MAX = 0.2               # design note
COLOUR_MAX = 40.0           # mean |RGB diff| against the median of the frames near it
COLOUR_NEAR = 0.1           # frames closer than this x reach (the frames' median distance to the SfM points) are
                            # not asked: they see it too big. Was 0.08 in model units until 11-12 (논문 E0: scale
                            # free): that is 0.137 x reach on 0015 (reach 0.584), 0.086 on 0022 (0.930)
COLOUR_SAMPLES = 12


def imread(p: Path, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def _qrot(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def read_frames(images_bin: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, int]]:
    """(name, R, t, observations x/y/id, camera id) per image of a COLMAP images.bin."""
    out = []
    with open(images_bin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _, qw, qx, qy, qz, tx, ty, tz, cam = struct.unpack("<i4d3di", f.read(64))
            name = b""
            while (ch := f.read(1)) != b"\0":
                name += ch
            m = struct.unpack("<Q", f.read(8))[0]
            obs = np.frombuffer(f.read(24 * m), dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
            out.append((name.decode(), _qrot(qw, qx, qy, qz), np.array([tx, ty, tz]), obs, cam))
    return out


def read_cameras(cameras_bin: Path) -> dict[int, tuple[int, int, int, np.ndarray]] | None:
    """{camera id: (model, width, height, params)}; None when a model's parameter count is unknown."""
    out = {}
    with open(cameras_bin, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            if model not in PARAMS:
                return None
            out[cid] = (model, w, h, np.array(struct.unpack("<%dd" % PARAMS[model], f.read(8 * PARAMS[model]))))
    return out


def _fish(cam):
    """(fx, fy, cx, cy), thin-prism terms (k1 k2 p1 p2 k3 k4 sx1 sy1); OPENCV_FISHEYE has no p, s. The pinholes
    give theirs in the same form (their distortion acts on x/z, y/z instead of on the angle)."""
    p, z = cam[3], np.zeros(8)
    if cam[0] in (0, 2, 3):
        z[:len(p) - 3] = p[3:]
        return np.array([p[0], p[0], p[1], p[2]]), z
    if cam[0] in (1, 4):
        z[:len(p) - 4] = p[4:]
        return p[:4], z
    if cam[0] == 5:
        return p[:4], np.array([p[4], p[5], 0, 0, p[6], p[7], 0, 0])
    return p[:4], p[4:12]


def _distort(a, b, k):
    k1, k2, p1, p2, k3, k4, sx, sy = k
    a2, b2, ab = a * a, b * b, a * b
    r2 = a2 + b2
    rad = r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
    return (a + a * rad + 2 * p1 * ab + p2 * (r2 + 2 * a2) + sx * r2,
            b + b * rad + 2 * p2 * ab + p1 * (r2 + 2 * b2) + sy * r2)


def _undistort(ad, bd, k):
    """Fixed point as COLMAP's iterative undistortion; a, b and whether it settled (not near the corners)."""
    a, b = ad.copy(), bd.copy()
    with np.errstate(all="ignore"):
        for _ in range(30):
            da, db = _distort(a, b, k)
            a, b = a - (da - ad), b - (db - bd)
        da, db = _distort(a, b, k)
        ok = np.hypot(da - ad, db - bd) < 1e-6
    return np.where(ok, a, 0), np.where(ok, b, 0), ok


def _lens(cam) -> float:
    """Fisheye: angle off the axis at the rim of the lens circle (the circle that fits in the image)."""
    (fx, fy, cx, cy), k = _fish(cam)
    a, b, _ = _undistort(np.array([0.98 * min(cx, cy) / fx]), np.zeros(1), k)
    return float(np.hypot(a, b)[0])


def rays(cam, vv, uu, h, w) -> tuple[np.ndarray, np.ndarray]:
    """Unit rays in the camera frame (COLMAP: x right, y down, z forward) through pixels (vv, uu) of an h x w map
    of the camera's image, and which of them fall inside the lens."""
    model, W, H = cam[:3]
    if model == EQUIRECT:
        lon = ((uu + 0.5) / w - 0.5) * 2 * np.pi
        lat = (0.5 - (vv + 0.5) / h) * np.pi           # + up
        return (np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], 1),
                np.ones(len(vv), bool))
    (fx, fy, cx, cy), k = _fish(cam)
    a, b, ok = _undistort(((uu + 0.5) * W / w - cx) / fx, ((vv + 0.5) * H / h - cy) / fy, k)
    if model in PINHOLE:
        d = np.stack([a, b, np.ones_like(a)], 1)
        return d / np.linalg.norm(d, axis=1, keepdims=True), ok
    th = np.hypot(a, b)                                 # angle off the lens axis
    s = np.sin(th) / np.maximum(th, 1e-9)
    return np.stack([a * s, b * s, np.cos(th)], 1), ok & (th < _lens(cam))


def _project(P, C, R, cam, h, w):
    """Rows / columns on an h x w map of world points P seen from (C, R), their distance, and which land in the
    image (no occlusion test)."""
    v = P - C
    r = np.linalg.norm(v, axis=1)
    x = np.einsum("ij,kj->ik", v, R)    # not @: OpenBLAS crashes when 노말 굽기 calls it from several threads (10-28)
    if cam[0] == EQUIRECT:
        lon = np.arctan2(x[:, 0], x[:, 2])
        lat = np.arcsin(np.clip(-x[:, 1] / np.maximum(r, 1e-12), -1, 1))
        u = np.clip(((lon / (2 * np.pi) + 0.5) * w).astype(int), 0, w - 1)
        vv = np.clip(((0.5 - lat / np.pi) * h).astype(int), 0, h - 1)
        return vv, u, r, np.ones(len(P), bool)
    (fx, fy, cx, cy), k = _fish(cam)
    W, H = cam[1:3]
    if cam[0] in PINHOLE:
        z = np.maximum(x[:, 2], 1e-9)
        with np.errstate(all="ignore"):                 # points behind or far off the side blow up: not ok
            da, db = _distort(x[:, 0] / z, x[:, 1] / z, k)
            u, vv = (fx * da + cx) * w / W, (fy * db + cy) * h / H
            ok = (x[:, 2] > 1e-6) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
        return np.where(ok, vv, 0).astype(int), np.where(ok, u, 0).astype(int), r, ok
    rxy = np.hypot(x[:, 0], x[:, 1])
    th = np.arctan2(rxy, x[:, 2])
    s = th / np.maximum(rxy, 1e-12)
    da, db = _distort(x[:, 0] * s, x[:, 1] * s, k)
    u = (fx * da + cx) * w / W
    vv = (fy * db + cy) * h / H
    ok = (th < _lens(cam)) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
    return np.clip(vv, 0, h - 1).astype(int), np.clip(u, 0, w - 1).astype(int), r, ok


def _at(img, vv, uu, h, w):
    return img[vv * img.shape[0] // h, uu * img.shape[1] // w]


# multiview recipe (논문 3.5–3.8, paper\seed_filter.py 0.08 2 80 8 8 13 1 0 with EDGE=0.1 VETO=2 VETO_RH=4 VETO_K=9
# VETO_FRAC=0.5 VETO_CELL=1 VETO_MINSEP=10 COLOUR=0; 11-16): 0022 258,771 / 0015 1,013,941 points
MV_STRIDE = 8               # floor and walls
MV_DEG = 80                 # no ray more than this off the lens axis (cast or veto)
MV_GRID, MV_CLIP = 16, 0.5  # per-region scale: 16x16 cells, log ratio clipped to +-0.5 around the frame's median
MV_EDGE, MV_EDGE_K = 0.1, 5     # skip pixels whose 5x5 window spans a depth ratio above 1.1
MV_NEAR, MV_TOL, MV_AGREE = 6, 0.08, 2  # agreement: the 6 nearest frames, |log| < 0.08, >= 2 and more than against
MV_VETO, MV_VETO_TOL, MV_VETO_FRAC = 2, 0.15, 0.5   # free space: >= 2 frames see past by 0.15 and more than see it
MV_VETO_RH, MV_VETO_CELL, MV_VETO_SEP, MV_VETO_K = 4, 1, 10, 9   # within 4h, one per h cell and lens, rays > 10 deg
                                                                  # apart, nearest depth in a 9x9 window


def _mv_frames(view, depths, frames, cams, xyz, where, floor_y, progress):
    """Per frame: depth scaled per region from its SfM observations, sky, mask, scales, wall cap, camera height."""
    F = []
    for i, (name, R, t, obs, cid) in enumerate(frames):
        progress(0.1 * i / len(frames), f"깊이 맵 읽기 {i + 1}/{len(frames)}")
        cam = cams[cid]
        W, H = cam[1:3]
        dp = depths / Path(name).with_suffix(".png")
        if not dp.is_file():
            continue
        dep = imread(dp).astype(np.float32)
        h, w = dep.shape[:2]
        mp, kp = view / "masks" / (name + ".png"), view / "sky_masks" / (name + ".png")
        msk = imread(mp, cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
        sky = imread(kp, cv2.IMREAD_GRAYSCALE) if kp.is_file() else None
        fl = floor_y
        if cam[0] in PINHOLE:
            fl = min(fl, rays(cam, np.array([H - 1]), np.array([W // 2]), H, W)[0][0, 1] / 2)
        C = -R.T @ t
        o = obs[obs["id"] >= 0]
        k = np.array([where.get(int(j), -1) for j in o["id"]], np.int64)
        o, k = o[k >= 0], k[k >= 0]
        oy = np.clip((o["y"] / H * h).astype(int), 0, h - 1)
        ox = np.clip((o["x"] / W * w).astype(int), 0, w - 1)
        r_sfm = np.linalg.norm(xyz[k] - C, axis=1)
        d = dep[oy, ox]

        def scale(sel):
            g = sel & (d > 0)
            return float(np.exp(np.median(np.log(r_sfm[g] / d[g])))) if g.sum() >= 30 else None

        oy_ = rays(cam, o["y"] * h / H - 0.5, o["x"] * w / W - 0.5, h, w)[0][:, 1]
        fsel = oy_ > OBS_Y
        sf = scale(fsel)
        hc = float(np.median(r_sfm[fsel] * oy_[fsel])) if fsel.sum() >= 30 else None
        off = np.ones(len(o), bool) if sky is None else _at(sky, oy, ox, h, w) < 128
        sw = scale(off) if off.sum() >= 50 else None
        far = float(np.percentile(r_sfm[off], 90)) if off.sum() >= 50 else 0
        if sw:                                  # per-region scale from the off-sky observations
            g = off & (d > 0)
            lr = np.log(r_sfm[g] / d[g])
            med = np.median(lr)
            lr = np.clip(lr, med - MV_CLIP, med + MV_CLIP)
            cy, cx = np.minimum(oy[g] * MV_GRID // h, MV_GRID - 1), np.minimum(ox[g] * MV_GRID // w, MV_GRID - 1)
            sm, cn = np.zeros((MV_GRID, MV_GRID), np.float32), np.zeros((MV_GRID, MV_GRID), np.float32)
            np.add.at(sm, (cy, cx), lr - med)
            np.add.at(cn, (cy, cx), 1)
            sm, cn = cv2.GaussianBlur(sm, (0, 0), 1.0), cv2.GaussianBlur(cn, (0, 0), 1.0)
            Lm = cv2.resize(np.where(cn > 0.5, sm / np.maximum(cn, 1e-6), 0).astype(np.float32), (w, h),
                            interpolation=cv2.INTER_LINEAR)
            dep = dep * np.exp(med + Lm).astype(np.float32)
            sf, sw = (1.0 if sf else None), 1.0
        ld = np.log(np.maximum(dep, 1e-6))
        kk = np.ones((MV_EDGE_K, MV_EDGE_K), np.uint8)
        F.append(dict(name=name, R=R, C=C, cid=cid, cam=cam, dep=dep, sky=sky, msk=msk, h=h, w=w, sf=sf, sw=sw,
                      far=far, hc=hc, fl=fl, edge=(cv2.dilate(ld, kk) - cv2.erode(ld, kk)) > np.log1p(MV_EDGE)))
    return F


def _mv_read(f, P, vmin=False):
    """Range frame f's scaled depth gives along the ray to each P, P's range from f, and whether f can tell.
    vmin: the nearest depth in a MV_VETO_K window (a thin thing seen anywhere near the projection counts)."""
    vv, uu, r, ok = _project(P, f["C"], f["R"], f["cam"], f["h"], f["w"])
    dirs, _ = rays(f["cam"], vv, uu, f["h"], f["w"])
    s = np.where(dirs[:, 1] > f["fl"], f["sf"] or 0, f["sw"] or 0)
    if vmin:
        if "dmin" not in f:
            dz = np.where(f["dep"] > 0, f["dep"], np.inf).astype(np.float32)
            f["dmin"] = cv2.erode(dz, np.ones((MV_VETO_K, MV_VETO_K), np.uint8))
        d = f["dmin"][vv, uu] * s
        d = np.where(np.isfinite(d), d, 0)
    else:
        d = f["dep"][vv, uu] * s
    ok &= d > 0
    if f["msk"] is not None:
        ok &= _at(f["msk"], vv, uu, f["h"], f["w"]) > 127
    return d, r, ok


def _mv_cast(view, F, walls, progress):
    """Cast every frame's pixels; keep those its neighbours agree on and no free-space view sees through."""
    Cs = np.array([f["C"] for f in F])
    hcs = [f["hc"] for f in F if f["hc"]]
    hc = float(np.median(hcs)) if hcs else None
    voters = set()
    if hc:                                  # one voter per (camera cell, lens)
        seen = set()
        for j, f in enumerate(F):
            key = (tuple(np.floor(f["C"] / (MV_VETO_CELL * hc)).astype(int)), f["cid"])
            if key not in seen:
                seen.add(key)
                voters.add(j)
    vr = MV_VETO_RH * hc if hc else 0
    cos_sep = np.cos(np.radians(MV_VETO_SEP))
    pts, cols, below = [], [], []
    n = dict(cast=0, cut_by_angle=0, cut_by_edge=0, cut_by_veto=0)
    for i, f in enumerate(F):
        progress(0.1 + 0.85 * i / len(F), f"시작점 {i + 1}/{len(F)}")
        casts = ([(True, f["sf"], np.inf)] if f["sf"] else []) + ([(False, f["sw"], f["far"])] if walls and f["sw"] else [])
        if not casts:
            continue
        img = imread(view / "images" / f["name"], cv2.IMREAD_COLOR)
        near = [j for j in np.argsort(np.linalg.norm(Cs - f["C"], axis=1)) if j != i][:MV_NEAR]
        lim = (f["far"] or np.inf) + vr
        cand = [j for j in range(len(F)) if j != i and j in voters and np.linalg.norm(F[j]["C"] - f["C"]) < lim]
        h, w = f["h"], f["w"]
        for floor, s, far in casts:
            vv, uu = (a.ravel() for a in np.mgrid[0:h:MV_STRIDE, 0:w:MV_STRIDE])
            dirs, inside = rays(f["cam"], vv, uu, h, w)
            sel = inside & ((dirs[:, 1] > f["fl"]) == floor)
            vv, uu, dirs = vv[sel], uu[sel], dirs[sel]
            dd = f["dep"][vv, uu] * s
            keep = (dd > 0) & (dd < far)
            if f["msk"] is not None:
                keep &= _at(f["msk"], vv, uu, h, w) > 127
            if not floor and f["sky"] is not None:
                keep &= _at(f["sky"], vv, uu, h, w) < 128
            n["cut_by_edge"] += int((keep & f["edge"][vv, uu]).sum())
            keep &= ~f["edge"][vv, uu]
            n["cast"] += int(keep.sum())
            th = np.degrees(np.arccos(np.clip(dirs[:, 2], -1, 1)))
            n["cut_by_angle"] += int((keep & (th >= MV_DEG)).sum())
            keep &= th < MV_DEG
            vv, uu, dirs, dd = vv[keep], uu[keep], dirs[keep], dd[keep]
            P = f["C"] + (dirs * dd[:, None]) @ f["R"]
            agree = np.zeros(len(P), np.int32)
            against = np.zeros(len(P), np.int32)
            for j in near:
                d, r, ok = _mv_read(F[j], P)
                e = np.log(np.maximum(d, 1e-12) / np.maximum(r, 1e-12))
                agree += ok & (np.abs(e) < MV_TOL)
                against += ok & (e > MV_TOL)            # j sees past where the point should be
            good = (agree >= MV_AGREE) & (agree > against)
            gi = np.nonzero(good)[0]
            if vr and len(gi):                          # free space: frames that see clearly past it remove it
                Pg = P[gi]
                src = Pg - f["C"]
                src /= np.maximum(np.linalg.norm(src, axis=1), 1e-12)[:, None]
                past, sees = np.zeros(len(P), np.int32), np.zeros(len(P), np.int32)
                for j in cand:
                    g = F[j]
                    loc = (Pg - g["C"]) @ g["R"].T
                    r0 = np.linalg.norm(loc, axis=1)
                    pre = np.degrees(np.arccos(np.clip(loc[:, 2] / np.maximum(r0, 1e-12), -1, 1))) < MV_DEG
                    pre &= (((Pg - g["C"]) / np.maximum(r0, 1e-12)[:, None]) * src).sum(1) < cos_sep
                    pre &= r0 < vr
                    sub = np.nonzero(pre)[0]
                    if not len(sub):
                        continue
                    d, r, ok = _mv_read(g, Pg[sub], vmin=True)
                    ev = np.log(np.maximum(d, 1e-12) / np.maximum(r, 1e-12))
                    past[gi[sub]] += ok & (ev > MV_VETO_TOL)
                    sees[gi[sub]] += ok & (np.abs(ev) <= MV_VETO_TOL)
                cut = (past >= MV_VETO) & (past > MV_VETO_FRAC * (past + sees))
                n["cut_by_veto"] += int((good & cut).sum())
                good &= ~cut
            pts.append(P[good])
            cols.append(_at(img, vv[good], uu[good], h, w)[:, ::-1])
            if floor:
                below.append(dirs[good][:, 1] * dd[good])
    return pts, cols, below, n


def thin_mean(P, col, voxel, budget=None):
    """One point per voxel, the mean of the points in it; the voxel grows by 1.25 until at most *budget* are left."""
    while True:
        u, inv, cnt = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        if budget is None or len(u) <= max(budget, 1):
            break
        voxel *= 1.25
    inv = inv.ravel()
    Q = np.zeros((len(u), 3))
    np.add.at(Q, inv, P)
    C = np.zeros((len(u), 3))
    np.add.at(C, inv, col.astype(np.float64))
    return Q / cnt[:, None], (C / cnt[:, None]).astype(np.uint8), voxel


def make(view: Path, depths: Path, out: Path, walls: bool = False, colour: bool = True, floor_deg: float = FLOOR_DEG,
         cap: int | None = None, voxel_div: float = 1 / VOXEL, share: float = SEED_SHARE, sfm: bool = True,
         progress: Callable[[float, str], None] = lambda f, m: None, skip: set[str] = frozenset(),
         points: Path | None = None, recipe: str = "basic") -> dict:
    """Writes *out* (SfM points + the depth points left, or the depth points alone when not *sfm*: the SfM points
    then only set the depth scale; XYZ+RGB PLY for spirula --seed-pointcloud) and
    <out>_dropped.ply (what the checks took out, magenta). *view*: the training view (images, masks, sky_masks,
    sparse/0). *skip*: images neither cast nor asked by the checks (시험 뷰; the view stage already leaves them out
    of the training view's model). *points*: a PLY (MVS fused.ply, 논문 A3) taking the depth points' place: the
    depths still set the voxel (the floor height), then it goes the same way, thinned to the same budget and checked."""
    sp = view / "sparse" / "0"
    cams = read_cameras(sp / "cameras.bin")
    if not cams or any(c[0] != EQUIRECT and c[0] not in FISHEYE + PINHOLE for c in cams.values()):
        return {"skipped": True, "note": "360 파노라마(등장방형) · 어안 · 일반(핀홀) 카메라에서만 만듭니다"}
    ids, xyz, rgb, _ = pe.read_points(sp / "points3D.bin")
    where = {int(p): k for k, p in enumerate(ids)}
    frames = [f for f in read_frames(sp / "images.bin") if f[0].replace("\\", "/") not in skip]
    pts, cols, dist, below, used = [], [], [], [], 0
    floor_y = np.sin(np.radians(floor_deg))
    fell_back = None
    if recipe == "multiview" and points is None:
        try:
            return _make_mv(view, depths, out, frames, cams, xyz, rgb, where, walls, floor_y, cap, voxel_div, share,
                            sfm, progress, len(skip), floor_deg)
        except MemoryError:     # shortcut: it holds every frame's depth (~11 B/px); go per frame if big jobs hit this
            fell_back = "다시점 방식은 메모리가 모자라 기본 방식으로 만들었습니다"
    for i, (name, R, t, obs, cid) in enumerate(frames):
        cam = cams[cid]
        W, H = cam[1:3]
        fl = floor_y            # a phone held level sees ~19 deg down at most (IMG_5709): floor = its lower half
        if cam[0] in PINHOLE:
            fl = min(fl, rays(cam, np.array([H - 1]), np.array([W // 2]), H, W)[0][0, 1] / 2)
        progress(0.4 * i / len(frames), f"시작점 {i + 1}/{len(frames)}")
        dp = depths / Path(name).with_suffix(".png")
        if not dp.is_file():
            continue
        dep = imread(dp).astype(np.float32)
        h, w = dep.shape[:2]
        mp, kp = view / "masks" / (name + ".png"), view / "sky_masks" / (name + ".png")
        msk = imread(mp, cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
        sky = imread(kp, cv2.IMREAD_GRAYSCALE) if kp.is_file() else None
        C = -R.T @ t
        o = obs[obs["id"] >= 0]
        k = np.array([where.get(int(j), -1) for j in o["id"]], np.int64)
        o, k = o[k >= 0], k[k >= 0]
        oy = np.clip((o["y"] / H * h).astype(int), 0, h - 1)
        ox = np.clip((o["x"] / W * w).astype(int), 0, w - 1)
        r_sfm = np.linalg.norm(xyz[k] - C, axis=1)
        d = dep[oy, ox]

        def scale(sel):
            g = sel & (d > 0)
            return float(np.exp(np.median(np.log(r_sfm[g] / d[g])))) if g.sum() >= 30 else None

        def grid(stride, floor):
            vv, uu = (a.ravel() for a in np.mgrid[0:h:stride, 0:w:stride])
            dirs, inside = rays(cam, vv, uu, h, w)
            sel = inside & ((dirs[:, 1] > fl) == floor)
            return vv[sel], uu[sel], dirs[sel]

        casts = []
        s = scale(rays(cam, o["y"] * h / H - 0.5, o["x"] * w / W - 0.5, h, w)[0][:, 1] > OBS_Y)   # floor and near
        if s:
            casts.append((*grid(FLOOR_STRIDE, True), s, np.inf, False))
        if walls:
            off = np.ones(len(o), bool) if sky is None else _at(sky, oy, ox, h, w) < 128
            s = scale(off) if off.sum() >= 50 else None
            if s:
                casts.append((*grid(WALL_STRIDE, False), s, float(np.percentile(r_sfm[off], 90)), True))
        if not casts:
            continue
        img = imread(view / "images" / name, cv2.IMREAD_COLOR)
        for vv, uu, dirs, s, far, off_sky in casts:
            dd = dep[vv, uu] * s
            keep = (dd > 0) & (dd < far)
            if msk is not None:
                keep &= _at(msk, vv, uu, h, w) > 127
            if off_sky and sky is not None:
                keep &= _at(sky, vv, uu, h, w) < 128
            vv, uu, dd = vv[keep], uu[keep], dd[keep]
            pts.append(C + (dirs[keep] * dd[:, None]) @ R)
            cols.append(_at(img, vv, uu, h, w)[:, ::-1])
            dist.append(dd)
            if not off_sky:
                below.append(dirs[keep][:, 1] * dd)     # how far under the camera: the floor gives its height
        used += 1
    if not pts:
        return {"skipped": True, "note": "깊이 맵에서 시작점을 만들 프레임이 없습니다"}
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    cast = len(pts)
    below = np.concatenate(below) if below else np.zeros(0)
    if not len(below):          # the voxel is the floor height over voxel_div: none, and it would be NaN (one point)
        return {"skipped": True, "note": "깊이 맵에 바닥이 잡히지 않아 시작점 간격을 정하지 못했습니다"}
    voxel = float(np.median(below)) / voxel_div
    dist = np.concatenate(dist)
    if points is not None:
        pts, cols = read_ply(points)
        cast = len(pts)
        cams_c = np.array([-R.T @ t for _, R, t, _, _ in frames])
        dist = np.concatenate([np.min(np.linalg.norm(pts[i:i + 20_000, None] - cams_c[None], axis=2), axis=1)
                               for i in range(0, len(pts), 20_000)]) if len(pts) else np.zeros(0)
    if voxel:
        budget = None if cap is None else max(int(cap * share) - len(xyz), 0)
        pts, cols, voxel = thin(pts, cols, dist, voxel, budget)
    nsfm = len(xyz)
    P = np.concatenate([xyz, pts])
    col = np.concatenate([rgb, cols]).astype(np.uint8)
    keep, info = check(view, frames, cams, P, col, nsfm, colour, lambda f, m: progress(0.4 + 0.55 * f, m))
    write_ply(out.with_name(out.stem + "_dropped.ply"), P[~keep], np.full(((~keep).sum(), 3), (255, 0, 255), np.uint8))
    if not sfm:
        keep[:nsfm] = False
    write_ply(out, P[keep], col[keep])
    return {"frames": used, "sfm": nsfm, "cast": cast, "voxel": voxel, "depth_points": len(P) - nsfm, "points": int(keep.sum()),
            "walls": walls, "floor_deg": floor_deg, "skipped_views": len(skip),
            "points_from": str(points) if points is not None else None, **info,
            **({"recipe": "basic", "note": fell_back} if fell_back else {})}


def _make_mv(view, depths, out, frames, cams, xyz, rgb, where, walls, floor_y, cap, voxel_div, share, sfm, progress,
             skipped, floor_deg) -> dict:
    """make() with the multiview recipe: mean-per-voxel thinning, no sky or colour check."""
    F = _mv_frames(view, depths, frames, cams, xyz, where, floor_y, progress)
    pts, cols, below, n = _mv_cast(view, F, walls, progress)
    if not pts or not sum(len(p) for p in pts):
        return {"skipped": True, "note": "깊이 맵에서 시작점을 만들 프레임이 없습니다"}
    below = np.concatenate(below) if below else np.zeros(0)
    if not len(below):
        return {"skipped": True, "note": "깊이 맵에 바닥이 잡히지 않아 시작점 간격을 정하지 못했습니다"}
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    passed = len(pts)
    budget = None if cap is None else int(cap * share) - len(xyz)
    pts, cols, voxel = thin_mean(pts, cols, float(np.median(below)) / voxel_div, budget)
    nsfm = len(xyz)
    P = np.concatenate([xyz, pts])
    col = np.concatenate([rgb, cols]).astype(np.uint8)
    keep = np.ones(len(P), bool)        # no sky / colour check: the recipe leaves both out (논문 3.8)
    write_ply(out.with_name(out.stem + "_dropped.ply"), P[:0], col[:0])     # none; an old one would mislead
    if not sfm:
        keep[:nsfm] = False
    write_ply(out, P[keep], col[keep])
    return {"recipe": "multiview", "frames": len(F), "sfm": nsfm, **n, "passed": passed, "voxel": voxel,
            "depth_points": len(P) - nsfm, "points": int(keep.sum()), "walls": walls, "floor_deg": floor_deg,
            "skipped_views": skipped, "points_from": None, "sky_dropped": 0, "colour_dropped": 0,
            "colour_check": False}


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(xyz float64, rgb uint8) of a binary little-endian PLY's vertices (COLMAP fused.ply: xyz, normals, rgb);
    grey where it has no colour."""
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4"}
    with open(path, "rb") as f:
        head = []
        while (raw := f.readline()) and (line := raw.decode("ascii", "replace").strip()) != "end_header":
            if f.tell() > 1 << 16:
                raise ValueError(f"PLY 머리가 끝나지 않음: {path}")
            if line:
                head.append(line.split())
        if not raw:
            raise ValueError(f"PLY 머리가 끝나지 않음: {path}")
        if ["format", "binary_little_endian", "1.0"] not in head:
            raise ValueError(f"binary_little_endian PLY만 읽습니다: {path}")
        n, fields, inside = 0, [], False
        for w in head:
            if w[:2] == ["element", "vertex"]:
                n, inside = int(w[2]), True
            elif w[0] == "element":
                inside = False
            elif w[0] == "property" and inside:
                if w[1] not in types:
                    raise ValueError(f"vertex의 속성 {' '.join(w[1:])}은 읽지 못합니다: {path}")
                fields.append((w[2], types[w[1]]))
        v = np.frombuffer(f.read(n * np.dtype(fields).itemsize), dtype=fields, count=n)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    names = v.dtype.names
    rgb = (np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8) if "red" in names
           else np.full((n, 3), 128, np.uint8))
    return xyz, rgb


def thin(P, col, dist, voxel, budget=None):
    """One point per voxel, the one cast from the nearest frame (its depth is the surest); the voxel grows by 1.25
    until at most *budget* points are left."""
    o = np.argsort(dist)
    while True:
        _, first = np.unique(np.floor(P[o] / voxel).astype(np.int64), axis=0, return_index=True)
        if budget is None or len(first) <= max(budget, 1):     # 0 (SfM over the budget) never got there
            break
        voxel *= 1.25
    k = o[np.sort(first)]
    return P[k], col[k], voxel


def check(view: Path, frames, cameras, P, col, nsfm, colour, progress) -> tuple[np.ndarray, dict]:
    """keep mask for P: the sky check on every point, the colour check on the depth points (index >= nsfm)."""
    n = len(P)
    cams = np.array([-R.T @ t for _, R, t, _, _ in frames])
    reach = float(np.median([np.percentile(np.linalg.norm(P[:nsfm] - C, axis=1), 50) for C in cams[::10]]))
    sky_n = np.zeros(n, np.int32); seen = np.zeros(n, np.int32)
    K = COLOUR_SAMPLES
    samp = np.full((n, K, 3), np.nan, np.float32) if colour else None
    best = np.full((n, K), np.inf, np.float32) if colour else None
    for i, ((name, R, t, _, cid), C) in enumerate(zip(frames, cams)):
        progress(i / len(frames), f"하늘 · 색 확인 {i + 1}/{len(frames)}")
        kp = view / "sky_masks" / (name + ".png")
        sk = imread(kp, cv2.IMREAD_GRAYSCALE) if kp.is_file() else None
        if sk is None and not colour:
            continue
        near = np.nonzero(np.linalg.norm(P - C, axis=1) < reach)[0]
        if not len(near):
            continue
        img = imread(view / "images" / name, cv2.IMREAD_COLOR) if colour else None
        h, w = (sk if sk is not None else img).shape[:2]
        vv, u, r, ok = _project(P[near], C, R, cameras[cid], h, w)
        near, vv, u, r = near[ok], vv[ok], u[ok], r[ok]
        seen[near] += 1
        if sk is not None:
            sky_n[near] += sk[vv, u] > 127
        if not colour:
            continue
        c = (near >= nsfm) & (r > COLOUR_NEAR * reach)
        mp = view / "masks" / (name + ".png")
        if mp.is_file():
            c &= _at(imread(mp, cv2.IMREAD_GRAYSCALE), vv, u, h, w) > 127
        if sk is not None:
            c &= sk[vv, u] <= 127
        idx = near[c]
        if not len(idx):
            continue
        cc = _at(img, vv[c], u[c], h, w)[:, ::-1].astype(np.float32)
        rr = r[c].astype(np.float32)
        slot = np.argmax(best[idx], axis=1)                   # replace the farthest sample kept so far
        better = rr < best[idx, slot]
        idx, slot, rr, cc = idx[better], slot[better], rr[better], cc[better]
        best[idx, slot] = rr
        samp[idx, slot] = cc
    share = np.where(seen > 0, sky_n / np.maximum(seen, 1), 0)
    drop_sky = share > SKY_MAX
    drop_col = np.zeros(n, bool)
    if colour:
        enough = np.sum(~np.isnan(samp[:, :, 0]), axis=1) >= 3
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(enough[:, None, None], samp, 0), axis=1)
        diff = np.abs(med - col.astype(np.float32)).mean(1)
        drop_col = (np.arange(n) >= nsfm) & enough & (diff > COLOUR_MAX)
    keep = ~(drop_sky | drop_col)
    return keep, {"sky_dropped": int(drop_sky.sum()), "colour_dropped": int((drop_col & ~drop_sky).sum()),
                  "colour_check": colour, "reach": round(reach, 4), "colour_near": round(COLOUR_NEAR * reach, 4)}


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    rec["p"], rec["c"] = xyz, rgb
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                 % len(rec)).encode())
        f.write(rec.tobytes())
