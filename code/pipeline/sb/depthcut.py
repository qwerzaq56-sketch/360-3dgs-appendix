"""지표면 아래 점, 깊이 판정 (ground.method: depth; depth rule --mode weighted --thick 4
--thick-floor 0, 11-13 확정).

groundcut measures the floor from the cameras' heights, so on a high deck the lower real ground beside it reads as
"under the floor" (0022: 9.8 %). Here each point asks the frames: the depth map is the surface a frame saw; a point
behind it in (nearly) every frame that looks its way, by the votes, is under or inside something nobody saw through.

  s_i   = median ratio SfM ray distance / map value over all the frame's observations (log median, as seedpts)
  asked = in the lens and the people mask, not sky, valid depth (and normal); the test views are not asked (no leak)
  c     = |normal . ray| (incidence), vote w = c * min(1, near * rho / D)   (rho: median camera-to-point distance)
  sigma = tau / max(c, cos_min);  D = s_i * map
  hidden: |p - C| > (1 + sigma) * s_i * (5 x 5 max of the map) + t, t = thick * H for a ray not looking more than
          down_deg down at a point above groundcut's floor (thick_floor), else 0: a crown or hedge is thick, a floor thin
  seen:   | |p - C| / D - 1 | <= sigma
  cut = asked >= min_frames, sum w >= min_weight, hidden w >= share * sum w, seen < seen_keep
Each part can be turned off (ground.judge in the preset or job): incidence 0, distance 0, thick 0, thick_floor None,
far > 0 (frames whose surface is farther than far * rho are not asked), dirs "down" (only downward rays).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .seedpts import _at, _project, imread, read_cameras, read_frames

JUDGE = {"tau": 0.15, "share": 0.9, "min_frames": 3, "down_deg": 10.0, "seen_keep": 2, "cos_min": 0.2,
         "incidence": 1, "distance": 1, "near": 1.0, "dirs": "all", "thick": 4.0, "thick_floor": 0.0, "far": 0.0,
         "min_weight": 1.5}


def _scale(dep, obs, where, xyz, C, W, H):
    o = obs[obs["id"] >= 0]
    k = np.array([where.get(int(j), -1) for j in o["id"]], np.int64)
    o, k = o[k >= 0], k[k >= 0]
    h, w = dep.shape
    d = dep[np.clip((o["y"] / H * h).astype(int), 0, h - 1), np.clip((o["x"] / W * w).astype(int), 0, w - 1)]
    g = (d > 0) & (d < 65000)
    if g.sum() < 30:
        return None
    return float(np.exp(np.median(np.log(np.linalg.norm(xyz[k[g]] - C, axis=1) / d[g]))))


def hidden_points(sparse: Path, ids: np.ndarray, xyz: np.ndarray, up, H: float, height: np.ndarray, depths: Path,
                  normals: Path, masks: Path, sky_masks: Path, test=frozenset(), judge: dict | None = None,
                  progress=None) -> tuple[np.ndarray, dict]:
    """(cut mask over *ids*, counts). *ids* / *xyz*: the model's points (points3D order); *height*: groundcut's
    height above the floor in H, same order; *H*: groundcut's camera height."""
    a = {**JUDGE, **{k: v for k, v in (judge or {}).items() if k in JUDGE}}
    up = np.asarray(up, float) / np.linalg.norm(up)
    where = {int(p): k for k, p in enumerate(ids)}
    cams = read_cameras(sparse / "cameras.bin")
    if cams is None:
        raise RuntimeError(f"깊이 판정: 이 카메라 모델은 읽지 못합니다 ({sparse / 'cameras.bin'})")
    frames = [f for f in read_frames(sparse / "images.bin") if f[0].replace("\\", "/") not in test]
    left_out = len(read_frames(sparse / "images.bin")) - len(frames) if test else 0
    Cs = np.array([-R.T @ t for _, R, t, _, _ in frames])
    rho = float(np.median([np.median(np.linalg.norm(xyz - c, axis=1)) for c in Cs[::10]])) if len(Cs) else 1.0
    down_z = np.sin(np.radians(a["down_deg"]))
    n = len(xyz)
    asked, hidden, seen = (np.zeros(n, np.int32) for _ in range(3))
    w_ask, w_hid = np.zeros(n), np.zeros(n)
    used = 0
    for fi, (name, R, t, obs, cid) in enumerate(frames):
        if progress and fi % 10 == 0:           # the engine's progress, heartbeat and pause
            progress(fi / max(len(frames), 1))
        dp = depths / Path(name).with_suffix(".png")
        if not dp.is_file():
            continue
        dep = imread(dp).astype(np.float32)
        cam = cams[cid]
        C = -R.T @ t
        s = _scale(dep, obs, where, xyz, C, cam[1], cam[2])
        if s is None:
            continue
        used += 1
        h, w = dep.shape
        dmax = cv2.dilate(np.where(dep < 65000, dep, 0), np.ones((5, 5), np.uint8))
        vv, uu, r, ok = _project(xyz, C, R, cam, h, w)
        d0 = dep[vv, uu]
        ok &= (d0 > 0) & (d0 < 65000)
        mp, kp = masks / (name + ".png"), sky_masks / (name + ".png")    # none: nothing masked (imread raises)
        if mp.is_file():
            ok &= _at(imread(mp, cv2.IMREAD_GRAYSCALE), vv, uu, h, w) > 127
        if kp.is_file():
            ok &= _at(imread(kp, cv2.IMREAD_GRAYSCALE), vv, uu, h, w) < 128
        D = s * d0
        rr = np.maximum(r, 1e-12)
        down = ((xyz - C) @ up) / rr < -down_z
        if a["incidence"]:                      # most of the cost: a normal map read per frame
            np_ = normals / Path(name).with_suffix(".png")
            if not np_.is_file():
                continue
            nm = imread(np_)
            nv = nm[vv * nm.shape[0] // h, uu * nm.shape[1] // w][:, ::-1].astype(np.float64) / 127.5 - 1
            nl = np.linalg.norm(nv, axis=1)
            ok &= nl > 0.5                      # (0, 0, 0): no normal (sky)
            ray = ((xyz - C) @ R.T) / rr[:, None]
            cs = np.clip(np.abs((nv * ray).sum(1)) / np.maximum(nl, 1e-9), 0, 1)
        else:
            cs = np.ones(n)
        if a["far"] > 0:
            ok &= D < a["far"] * rho
        if a["dirs"] == "down":
            ok &= down
        sig = a["tau"] / np.maximum(cs, a["cos_min"])
        wt = cs * (np.minimum(1.0, a["near"] * rho / np.maximum(D, 1e-9)) if a["distance"] else 1.0)
        thick = 0.0
        if a["thick"] > 0:
            thick = np.where(down, 0.0, a["thick"] * H)
            if a["thick_floor"] is not None:
                thick = np.where(height < a["thick_floor"], 0.0, thick)
        hid = ok & (r > (1 + sig) * s * dmax[vv, uu] + thick)
        asked += ok
        hidden += hid
        seen += ok & (np.abs(r / np.maximum(D, 1e-9) - 1) <= sig)
        w_ask += np.where(ok, wt, 0)
        w_hid += np.where(hid, wt, 0)
    cut = ((asked >= a["min_frames"]) & (w_ask >= a["min_weight"]) & (w_hid >= a["share"] * np.maximum(w_ask, 1e-9))
           & (seen < a["seen_keep"]))
    return cut, {"frames_used": used, "test_left_out": left_out, "too_few_frames": int((asked < a["min_frames"]).sum()),
                 "rho": rho, "under_floor": int((cut & (height < 0)).sum()), "judge": a}
