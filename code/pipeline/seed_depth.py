"""Depth starting points (C2, C3): monocular depth cast back into the scene, kept where neighbouring views agree.

Port of the paper's seed_filter.py run with the settings below (the branches the paper did not use are left out;
what remains is the same arithmetic in the same order, so the output is the same file).

Per training frame: its depth map (MoGe-2, from `spirula geometry --depth`) is scaled to the SfM points it sees,
by a smooth per-region map (GRID x GRID cells, `local`). Rays are cast on a stride (floor and walls apart), not
through the people / lens mask or (walls) the sky mask, not on a depth jump (`edge`), and not more than `max_deg`
off the lens axis. A cast point stays when at least `min_agree` of the `near` nearest frames read the same range
(|log ratio| < `tol`) and more agree than see past it; then frames within `veto_rh` x the camera height that see
clearly past it (`veto_tol`) take it out (`veto`, `veto_frac`, one voter per camera cell, not along the same ray).
One point per voxel (the mean), the voxel grown until the budget fits. The SfM points go first in the file.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .sb import pointedit as pe
from .sb import seedpts as sd

# the paper's values (its depth-seed run of 2026-11-16): seed_filter.py 0.08 2 80 8 8 13 1 0 with
# EDGE=0.1 EDGE_K=5 VETO=2 VETO_TOL=0.15 VETO_RH=4 VETO_DEG=80 VETO_K=9 VETO_FRAC=0.5 VETO_CELL=1 VETO_MINSEP=10,
# COLOUR=0 and SKYUP_MODE=off (its sky and colour checks keep every point: they are not run here)
PAPER = dict(tol=0.08, min_agree=2, max_deg=80.0, floor_stride=8, wall_stride=8, voxel_div=13.0, local=True,
             near=6, grid=16, edge=0.1, edge_k=5, veto=2, veto_tol=0.15, veto_rh=4.0, veto_deg=80.0, veto_k=9,
             veto_frac=0.5, veto_cell=1.0, veto_minsep=10.0)


def depth_points(view: Path, p: dict, log=print, sparse: Path | None = None,
                 sky_masks: Path | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(points (N,3), colours (N,3) uint8, stats) cast from the training dataset *view* (images, masks, sky_masks,
    depths, and the model *sparse*, default view/sparse/0), thinned so that they and the model's points fit the
    seed budget."""
    TOL, MIN_AGREE, MAX_DEG = p["tol"], p["min_agree"], p["max_deg"]
    SF, SW, VDIV, LOCAL, GRID, NEAR = p["floor_stride"], p["wall_stride"], p["voxel_div"], p["local"], p["grid"], p["near"]
    EDGE, EDGE_K = p["edge"], p["edge_k"]
    VETO, VETO_TOL, VETO_DEG, VETO_K = p["veto"], p["veto_tol"], p["veto_deg"], p["veto_k"]
    VETO_FRAC, VETO_CELL, VETO_MINSEP = p["veto_frac"], p["veto_cell"], p["veto_minsep"]
    FLOOR_DEG = MAX_DEG
    depths = view / "depths"
    sp = sparse or view / "sparse" / "0"
    cams = sd.read_cameras(sp / "cameras.bin")
    ids, xyz, rgb, _ = pe.read_points(sp / "points3D.bin")
    where = {int(q): k for k, q in enumerate(ids)}
    frames = sd.read_frames(sp / "images.bin")
    Cs = np.array([-R.T @ t for _, R, t, _, _ in frames])
    fl = np.sin(np.radians(sd.FLOOR_DEG))
    t0 = time.time()

    F = []
    for name, R, t, obs, cid in frames:
        cam = cams[cid]; W, H = cam[1:3]
        dep = sd.imread(depths / Path(name).with_suffix(".png")).astype(np.float32)
        h, w = dep.shape[:2]
        sky = sd.imread((sky_masks or view / "sky_masks") / (name + ".png"), cv2.IMREAD_GRAYSCALE)
        msk = sd.imread(view / "masks" / (name + ".png"), cv2.IMREAD_GRAYSCALE)
        C = -R.T @ t
        o = obs[obs["id"] >= 0]
        k = np.array([where.get(int(j), -1) for j in o["id"]], np.int64)
        o, k = o[k >= 0], k[k >= 0]
        oy = np.clip((o["y"] / H * h).astype(int), 0, h - 1); ox = np.clip((o["x"] / W * w).astype(int), 0, w - 1)
        r_sfm = np.linalg.norm(xyz[k] - C, axis=1); d = dep[oy, ox]

        def scale(sel):
            g = sel & (d > 0)
            return float(np.exp(np.median(np.log(r_sfm[g] / d[g])))) if g.sum() >= 30 else None
        od = sd.rays(cam, o["y"] * h / H - 0.5, o["x"] * w / W - 0.5, h, w)[0]
        s_floor = scale(od[:, 1] > sd.OBS_Y)
        fsel = od[:, 1] > sd.OBS_Y
        hc = float(np.median(r_sfm[fsel] * od[fsel, 1])) if fsel.sum() >= 30 else None
        off = sd._at(sky, oy, ox, h, w) < 128
        s_wall = scale(off) if off.sum() >= 50 else None
        far = float(np.percentile(r_sfm[off], 90)) if off.sum() >= 50 else 0
        if LOCAL and s_wall:
            g = off & (d > 0)
            lr = np.log(r_sfm[g] / d[g]); med = np.median(lr)
            lr = np.clip(lr, med - 0.5, med + 0.5)
            cy = np.minimum(oy[g] * GRID // h, GRID - 1); cx = np.minimum(ox[g] * GRID // w, GRID - 1)
            sm = np.zeros((GRID, GRID), np.float32); cn = np.zeros((GRID, GRID), np.float32)
            np.add.at(sm, (cy, cx), lr - med); np.add.at(cn, (cy, cx), 1)
            sm = cv2.GaussianBlur(sm, (0, 0), 1.0); cn = cv2.GaussianBlur(cn, (0, 0), 1.0)
            Lm = np.where(cn > 0.5, sm / np.maximum(cn, 1e-6), 0).astype(np.float32)
            Lm = cv2.resize(Lm, (w, h), interpolation=cv2.INTER_LINEAR)
            dep = dep * np.exp(med + Lm).astype(np.float32)
            s_floor = 1.0 if s_floor else None
            s_wall = 1.0
        edge = None
        if EDGE:
            ld = np.log(np.maximum(dep, 1e-6)); kk = np.ones((EDGE_K, EDGE_K), np.uint8)
            edge = (cv2.dilate(ld, kk) - cv2.erode(ld, kk)) > np.log1p(EDGE)
        F.append(dict(name=name, R=R, C=C, cam=cam, dep=dep, sky=sky, msk=msk, h=h, w=w, sf=s_floor, sw=s_wall,
                      far=far, hc=hc, edge=edge))

    HC_MED = float(np.median([f["hc"] for f in F if f["hc"]]))
    VKEEP = set()
    if VETO_CELL:                               # one frame per (camera-position cell, lens) votes in the veto
        seen_key = set()
        for j, f_ in enumerate(F):
            key = (tuple(np.floor(f_["C"] / (VETO_CELL * HC_MED)).astype(int)), id(f_["cam"]))
            if key not in seen_key:
                seen_key.add(key); VKEEP.add(j)
        log(f"veto voters: {len(VKEEP)} of {len(F)} frames (cell {VETO_CELL:g} x camera height)")
    VETO_R = p["veto_rh"] * HC_MED
    log(f"veto radius {VETO_R:.3f} = {p['veto_rh']:g} x camera height {HC_MED:.3f}")

    def read_range(j, P, vmin=False):
        f = F[j]
        vv, uu, r, ok = sd._project(P, f["C"], f["R"], f["cam"], f["h"], f["w"])
        dirs, _ = sd.rays(f["cam"], vv, uu, f["h"], f["w"])
        s = np.where(dirs[:, 1] > fl, f["sf"] or 0, f["sw"] or 0)
        if vmin and VETO_K > 1:
            if "dmin" not in f:
                dz = np.where(f["dep"] > 0, f["dep"], np.inf).astype(np.float32)
                f["dmin"] = cv2.erode(dz, np.ones((VETO_K, VETO_K), np.uint8))
            d = f["dmin"][vv, uu] * s
            d = np.where(np.isfinite(d), d, 0)
        else:
            d = f["dep"][vv, uu] * s
        ok &= (d > 0) & (sd._at(f["msk"], vv, uu, f["h"], f["w"]) > 127)
        return d, r, ok

    pts, cols, below = [], [], []
    n_cast = n_deg = n_edge = n_veto = 0
    for i, f in enumerate(F):
        casts = []
        if f["sf"]:
            casts.append((SF, True, f["sf"], np.inf))
        if f["sw"]:
            casts.append((SW, False, f["sw"], f["far"]))
        if not casts:
            continue
        img = sd.imread(view / "images" / f["name"], cv2.IMREAD_COLOR)
        near = [j for j in np.argsort(np.linalg.norm(Cs - f["C"], axis=1)) if j != i][:NEAR]
        for stride, floor, s, far in casts:
            h, w = f["h"], f["w"]
            vv, uu = (a.ravel() for a in np.mgrid[0:h:stride, 0:w:stride])
            dirs, inside = sd.rays(f["cam"], vv, uu, h, w)
            sel = inside & ((dirs[:, 1] > fl) == floor)
            vv, uu, dirs = vv[sel], uu[sel], dirs[sel]
            dd = f["dep"][vv, uu] * s
            lim = np.full(len(dd), FLOOR_DEG if floor else MAX_DEG)
            keep = (dd > 0) & (dd < far) & (sd._at(f["msk"], vv, uu, h, w) > 127)
            if not floor:
                keep &= sd._at(f["sky"], vv, uu, h, w) < 128
            if f["edge"] is not None:
                n_edge += (keep & f["edge"][vv, uu]).sum()
                keep &= ~f["edge"][vv, uu]
            n_cast += keep.sum()
            th = np.degrees(np.arccos(np.clip(dirs[:, 2], -1, 1)))
            n_deg += (keep & (th >= lim)).sum()
            keep &= th < lim
            vv, uu, dirs, dd = vv[keep], uu[keep], dirs[keep], dd[keep]
            P = f["C"] + (dirs * dd[:, None]) @ f["R"]
            agree = np.zeros(len(P), np.int32); against = np.zeros(len(P), np.int32)
            for j in near:
                d, r, ok = read_range(j, P)
                e = np.log(np.maximum(d, 1e-12) / np.maximum(r, 1e-12))
                agree += ok & (np.abs(e) < TOL)
                against += ok & (e > TOL)            # j sees past where the point should be
            good = (agree >= MIN_AGREE) & (agree > against)
            if not MIN_AGREE:                        # min_agree = 0: no agreement asked at all (ablation A1)
                good[:] = True
            if VETO:                                 # free space: frames that see clearly past the point remove it
                seen_past = np.zeros(len(P), np.int32); seen_ok = np.zeros(len(P), np.int32)
                gi = np.nonzero(good)[0]
                Pg_ = P[gi]; src = Pg_ - f["C"]; r_src = np.linalg.norm(src, axis=1)
                src /= np.maximum(r_src, 1e-12)[:, None]
                lim_c = (f["far"] or np.inf) + VETO_R
                cand = [j for j in range(len(F)) if j != i and np.linalg.norm(F[j]["C"] - f["C"]) < lim_c]
                if VETO_CELL:
                    cand = [j for j in cand if j in VKEEP]
                for j in cand:
                    if j == i:
                        continue
                    loc = (Pg_ - F[j]["C"]) @ F[j]["R"].T
                    r0 = np.linalg.norm(loc, axis=1)
                    pre = np.degrees(np.arccos(np.clip(loc[:, 2] / np.maximum(r0, 1e-12), -1, 1))) < VETO_DEG
                    if VETO_MINSEP:                  # a view along nearly the same ray cannot tell a range error
                        vj0 = (Pg_ - F[j]["C"]) / np.maximum(r0, 1e-12)[:, None]
                        pre &= (vj0 * src).sum(1) < np.cos(np.radians(VETO_MINSEP))
                    pre &= r0 < VETO_R
                    sub = np.nonzero(pre)[0]
                    if not len(sub):
                        continue
                    d, r, ok = read_range(j, Pg_[sub], vmin=True)
                    ev = np.log(np.maximum(d, 1e-12) / np.maximum(r, 1e-12))
                    seen_past[gi[sub]] += ok & (ev > VETO_TOL)
                    seen_ok[gi[sub]] += ok & (np.abs(ev) <= VETO_TOL)
                vcut = (seen_past >= VETO) & (seen_past > VETO_FRAC * (seen_past + seen_ok))
                n_veto += (good & vcut).sum()
                good &= ~vcut
            pts.append(P[good]); cols.append(sd._at(img, vv[good], uu[good], h, w)[:, ::-1])
            if floor:
                below.append(dirs[good][:, 1] * dd[good])
        if i % 20 == 0:
            log(f"{i}/{len(F)} {time.time() - t0:.0f}s")

    pts, cols = np.concatenate(pts), np.concatenate(cols)
    voxel = float(np.median(np.concatenate(below))) / VDIV
    budget = int(2_000_000 * sd.SEED_SHARE) - len(xyz)      # mean per voxel, growing the voxel until the budget fits
    while True:
        key = np.floor(pts / voxel).astype(np.int64)
        u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        if len(u) <= budget:
            break
        voxel *= 1.25
    inv = inv.ravel()
    P = np.zeros((len(u), 3)); np.add.at(P, inv, pts); P /= cnt[:, None]
    Cc = np.zeros((len(u), 3)); np.add.at(Cc, inv, cols.astype(np.float64)); Cc = (Cc / cnt[:, None]).astype(np.uint8)
    stats = {**p, "cast": int(n_cast), "cut_by_angle": int(n_deg), "cut_by_edge": int(n_edge),
             "cut_by_veto": int(n_veto), "passed": int(len(pts)), "voxel": voxel, "voxels": int(len(u)),
             "seconds": round(time.time() - t0)}
    return P, Cc, stats


def make(view: Path, out: Path, cast_model: Path | None = None, params: dict | None = None, log=print,
         sky_masks: Path | None = None) -> dict:
    """out/seed.ply = the training model's SfM points (view/sparse/0) then the depth points cast with *cast_model*
    (default: the same model). The paper's C2 casts with the C3 model (sky and ground cuts) and starts with its own
    (ground cut only), so C2 and C3 share the depth part."""
    p = {**PAPER, **(params or {})}
    sfm_model = view / "sparse" / "0"
    P, C, stats = depth_points(view, p, log, cast_model, sky_masks)
    _, xyz, rgb, _ = pe.read_points(sfm_model / "points3D.bin")
    out.mkdir(parents=True, exist_ok=True)
    sd.write_ply(out / "seed.ply", np.concatenate([xyz, P]), np.concatenate([rgb, C]).astype(np.uint8))
    stats.update(sfm=len(xyz), depth=len(P), points=len(xyz) + len(P), sfm_model=str(sfm_model),
                 cast_model=str(cast_model or sfm_model))
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(f"seed {len(xyz) + len(P):,} = SfM {len(xyz):,} + depth {len(P):,} -> {out / 'seed.ply'}")
    return stats
