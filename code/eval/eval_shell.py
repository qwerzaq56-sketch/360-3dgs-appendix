r"""Shell opacity: how much of the rendered opacity sits ON the surface a geometry model says is there.

Not a geometric-accuracy metric: the reference only says WHERE the surface is (a locator); the score is how opaque
the trained model is there and where the rest of its opacity went. It extends SOS (NGS, NeurIPS 2025: render the
surface and the infill in two flat colours) from objects with a hull to open scenes with an external depth+normal
reference. Three steps, all CPU except the render:

  ref    <train_dataset> <out.npz>
         Reference surface from the dataset's monocular depths + normals of the TRAINING frames (sparse/0 already
         leaves the test views out). Depth scale per frame from its SfM observations as pipeline/sb/seedpts.py does (floor
         rays: floor scale; others: off-sky scale, capped at that frame's SfM p90). Masked / sky pixels dropped.
         Normals to world, turned toward the camera, then voxel-averaged: per voxel mean position, mean normal and
         its resultant length (1 = all frames agree; low on leaves, railings: not confident).
  split  <ref.npz> <model.ply> <out.ply> [--k 0.1]
         Each splat to its 8 nearest confident reference voxels -> local plane (mean point, mean normal);
         s = signed distance along the normal (+ = camera side). delta = k x distance to the nearest training
         camera (the reference is coarse far away). shell |s|<=delta -> green, front s>delta -> red,
         behind s<-delta -> blue, no reference near (nearest voxel farther than the splat's camera distance, or
         beside the plane rather than over it) -> black. SH rest zeroed; opacity, scale, rotation kept.
  score  <ref.npz> <views> <render dir> <out.json>
         Over the test faces' floor (label 170) and rest (255) pixels that the reference covers (confident voxels
         drawn as discs of their own size, so near and far both fill):
           shell   mean G   (opacity on the surface; 1 = opaque shell)
           front   mean R   (opacity in front of it: floaters)
           behind  mean B   (opacity behind it: seen THROUGH the surface, e.g. under-floor splats)
           empty   1 - alpha (nothing at all)
           unref   alpha - (R+G+B)
           hole50 / hole90   share with G < 0.5 / < 0.9
           masked  share with alpha >= 0.9 but G < 0.5 (looks filled, but not by the surface: the C1 floor case)
         plus per-view means for a bootstrap (pairs of conditions are left to the caller).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository: pipeline.sb
from pipeline.sb.seedpts import OBS_Y, _at, imread, rays, read_cameras, read_frames  # noqa: E402  (read only)
from pipeline.sb import pointedit as pe  # noqa: E402

FLOOR_Y = np.sin(np.radians(20))    # seedpts.FLOOR_DEG
STRIDE = 8
VOX_DIV = 6                         # voxel = camera height / 6
CONF = 0.8                          # normal resultant length for a confident voxel
C0 = 0.28209479177387814


def build_ref(ds: Path, out: Path):
    sp = ds / "sparse" / "0"
    cams = read_cameras(sp / "cameras.bin")
    ids, xyz, _, _ = pe.read_points(sp / "points3D.bin")
    where = {int(p): k for k, p in enumerate(ids)}
    frames = read_frames(sp / "images.bin")
    P, N, below, CC = [], [], [], []
    for i, (name, R, t, obs, cid) in enumerate(frames):
        cam = cams[cid]
        W, H = cam[1:3]
        stem = Path(name).with_suffix(".png")
        dp, nq = ds / "depths" / stem, ds / "normals" / stem
        if not (dp.is_file() and nq.is_file()):
            continue
        dep = imread(dp).astype(np.float32)
        if dep.ndim == 3:
            dep = dep[..., 0]
        h, w = dep.shape
        nim = imread(nq, cv2.IMREAD_COLOR)
        mp, kp = ds / "masks" / (name + ".png"), ds / "sky_masks" / (name + ".png")
        msk = imread(mp, cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
        sky = imread(kp, cv2.IMREAD_GRAYSCALE) if kp.is_file() else None
        C = -R.T @ t
        CC.append(C)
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

        s_f = scale(rays(cam, o["y"] * h / H - 0.5, o["x"] * w / W - 0.5, h, w)[0][:, 1] > OBS_Y)
        off = np.ones(len(o), bool) if sky is None else _at(sky, oy, ox, h, w) < 128
        s_w = scale(off) if off.sum() >= 50 else None
        far = float(np.percentile(r_sfm[off], 90)) if off.sum() >= 50 else np.inf
        vv, uu = (a.ravel() for a in np.mgrid[0:h:STRIDE, 0:w:STRIDE])
        dirs, inside = rays(cam, vv, uu, h, w)
        floor = dirs[:, 1] > FLOOR_Y
        sc = np.where(floor, s_f or np.nan, s_w or np.nan)
        dd = dep[vv, uu] * sc
        keep = inside & np.isfinite(dd) & (dd > 0) & (floor | (dd < far))
        if msk is not None:
            keep &= _at(msk, vv, uu, h, w) > 127
        if sky is not None:
            keep &= _at(sky, vv, uu, h, w) < 128
        nv = _at(nim, vv, uu, h, w)[:, ::-1].astype(np.float32) / 127.5 - 1
        nl = np.linalg.norm(nv, axis=1)
        keep &= nl > 0.5
        if not keep.any():
            continue
        p = C + (dirs[keep] * dd[keep, None]) @ R
        n = (nv[keep] / nl[keep, None]) @ R
        n *= np.sign(np.einsum("ij,ij->i", n, C - p))[:, None] + (np.einsum("ij,ij->i", n, C - p) == 0)[:, None]
        P.append(p.astype(np.float32))
        N.append(n.astype(np.float32))
        fk = floor[keep]
        below.append(dirs[keep][fk, 1] * dd[keep][fk])
        if i % 50 == 0:
            print(f"ref {i + 1}/{len(frames)}  points {sum(map(len, P))}", flush=True)
    P, N = np.concatenate(P), np.concatenate(N)
    hc = float(np.median(np.concatenate(below)))
    vox = hc / VOX_DIV
    key = np.floor(P / vox).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    Q = np.zeros((len(cnt), 3)); NS = np.zeros((len(cnt), 3))
    np.add.at(Q, inv, P); np.add.at(NS, inv, N)
    Q /= cnt[:, None]
    res = np.linalg.norm(NS, axis=1) / cnt
    NM = NS / np.maximum(np.linalg.norm(NS, axis=1, keepdims=True), 1e-9)
    ok = cnt >= 2
    np.savez_compressed(out, q=Q[ok].astype(np.float32), n=NM[ok].astype(np.float32), res=res[ok].astype(np.float32),
                        cnt=cnt[ok].astype(np.int32), cams=np.array(CC, np.float32), voxel=vox, cam_height=hc)
    info = {"frames": len(CC), "points": len(P), "voxels": int(ok.sum()), "confident": int((res[ok] >= CONF).sum()),
            "voxel": vox, "cam_height": hc}
    print(json.dumps(info))
    return info


def read_ply(path: Path):
    with open(path, "rb") as f:
        hdr, props = b"", []
        while not hdr.endswith(b"end_header\n"):
            line = f.readline()
            hdr += line
            t = line.split()
            if t[:1] == [b"element"]:
                n = int(t[2])
            if t[:1] == [b"property"]:
                props.append((t[2].decode(), {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}[t[1].decode()]))
        data = np.frombuffer(f.read(), dtype=props, count=n).copy()
    return hdr, data


def split(ref: Path, model: Path, out: Path, k: float):
    r = np.load(ref)
    conf = r["res"] >= CONF
    q, nrm = r["q"][conf], r["n"][conf]
    vox = float(r["voxel"])
    hdr, d = read_ply(model)
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    dcam, _ = cKDTree(r["cams"]).query(X)
    dist, idx = cKDTree(q).query(X, k=8, workers=-1)
    qm = q[idx].mean(1)
    nm = nrm[idx].sum(1)
    nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-9)
    v = X - qm
    s = np.einsum("ij,ij->i", v, nm)
    lat = np.sqrt(np.maximum(np.einsum("ij,ij->i", v, v) - s * s, 0))
    delta = np.maximum(k * dcam, vox)
    unref = (dist[:, 0] > np.maximum(dcam, 4 * vox)) | (lat > np.maximum(2 * delta, 4 * vox))
    cls = np.where(unref, 3, np.where(np.abs(s) <= delta, 1, np.where(s > 0, 0, 2)))   # 0 front 1 shell 2 behind 3 none
    rgb = np.zeros((len(d), 3))
    for c in range(3):
        rgb[cls == c, c] = 1.0
    for c in range(3):
        d[f"f_dc_{c}"] = (rgb[:, c] - 0.5) / C0
    for nme in d.dtype.names:
        if nme.startswith("f_rest_"):
            d[nme] = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(hdr)
        f.write(d.tobytes())
    a = 1 / (1 + np.exp(-d["opacity"].astype(np.float64)))
    names = ["front", "shell", "behind", "unref"]
    info = {"model": str(model), "k": k, "splats": len(d),
            "count": {names[c]: int((cls == c).sum()) for c in range(4)},
            "opacity_mass": {names[c]: float(a[cls == c].sum() / a.sum()) for c in range(4)}}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))


def _views(views: Path):
    cams = {}
    for line in (views / "sparse" / "0" / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            t = line.split()
            cams[int(t[0])] = tuple(map(float, t[2:8]))       # w h f cx cy
    lines = [x for x in (views / "sparse" / "0" / "images.txt").read_text().splitlines() if x and not x.startswith("#")]
    out = []
    for line in (x for x in lines if len(x.split()) == 10):
        t = line.split()
        qw, qx, qy, qz, tx, ty, tz = map(float, t[1:8])
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        out.append((t[9], R, np.array([tx, ty, tz]), cams[int(t[8])]))
    return out


def coverage(q, vox, R, t, cam):
    w, h, f, _, cx, cy = cam
    x = q @ R.T + t
    z = x[:, 2]
    ok = z > 1e-6
    x, z = x[ok], z[ok]
    u, v = f * x[:, 0] / z + cx, f * x[:, 1] / z + cy
    rad = np.clip(f * vox / z, 1, 60)
    ok = (u >= -rad) & (u < w + rad) & (v >= -rad) & (v < h + rad)
    u, v, rad = u[ok], v[ok], rad[ok]
    m = np.zeros((int(h), int(w)), np.uint8)
    for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 61)):
        sel = (rad >= lo) & (rad < hi)
        if not sel.any():
            continue
        b = np.zeros_like(m)
        uu, vv = np.clip(u[sel].astype(int), 0, int(w) - 1), np.clip(v[sel].astype(int), 0, int(h) - 1)
        b[vv, uu] = 1
        r = int(np.ceil(hi))
        m |= cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return m.astype(bool)


def score(ref: Path, views: Path, rdir: Path, out: Path):
    r = np.load(ref)
    q = r["q"][r["res"] >= CONF].astype(np.float64)
    vox = float(r["voxel"])
    keys = ["shell", "front", "behind", "empty", "unref", "hole50", "hole90", "masked"]
    acc = {reg: {k: 0.0 for k in keys} | {"px": 0} for reg in ("floor", "rest", "all")}
    per_view = {}
    for name, R, t, cam in _views(views):
        lab = cv2.imread(str(views / "eval_masks" / name), cv2.IMREAD_GRAYSCALE)
        img = cv2.imread(str(rdir / "render" / name), cv2.IMREAD_COLOR)
        al = cv2.imread(str(rdir / "alpha" / name), cv2.IMREAD_GRAYSCALE)
        if lab is None or img is None or al is None:
            raise SystemExit(f"missing {name}")
        B, G, Rr = (img[..., c].astype(np.float32) / 255 for c in range(3))
        A = al.astype(np.float32) / 255
        cov = coverage(q, vox, R, t, cam)
        view = name.split("_")[0]
        for reg, sel in (("floor", cov & (lab == 170)), ("rest", cov & (lab == 255))):
            n = int(sel.sum())
            if not n:
                continue
            g, rr, b, a = G[sel], Rr[sel], B[sel], A[sel]
            vals = {"shell": g.sum(), "front": rr.sum(), "behind": b.sum(), "empty": (1 - a).sum(),
                    "unref": np.clip(a - rr - g - b, 0, 1).sum(), "hole50": (g < 0.5).sum(), "hole90": (g < 0.9).sum(),
                    "masked": ((a >= 0.9) & (g < 0.5)).sum()}
            for R2 in (reg, "all"):
                for k2 in keys:
                    acc[R2][k2] += float(vals[k2])
                acc[R2]["px"] += n
            pv = per_view.setdefault(view, {}).setdefault(reg, {k2: 0.0 for k2 in keys} | {"px": 0})
            for k2 in keys:
                pv[k2] += float(vals[k2])
            pv["px"] += n
    for reg in acc:
        for k2 in keys:
            acc[reg][k2] = acc[reg][k2] / max(acc[reg]["px"], 1)
    for v in per_view.values():
        for reg in v.values():
            for k2 in keys:
                reg[k2] /= max(reg["px"], 1)
    res = {"render": str(rdir), "ref": str(ref), **acc, "per_view": per_view}
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: {k2: round(v2, 4) for k2, v2 in v.items()} for k, v in acc.items()}))


# ---- SIOC: sky-induced occlusion contribution (design note) -------------------------------------------------
# skypaint <train_dataset> <model.ply> <out.ply> [--share 0.5]
#   Sky class K: splats whose centre lands in the sky mask in more than --share of the training frames it projects
#   into (eval_splats.py's vote WITHOUT its rho distance limit: far sky splats are exactly the ones we want).
#   K -> white, the rest -> black; opacity / scale / rotation kept, so the render's value at a pixel is the opacity
#   K put there in front of whatever it covers (occlusion order is the renderer's).
# elevate <views> <ref.npz> <out views> --h 1 --theta 15
#   Horizontal test faces lifted by h x camera height along world up and pitched down by theta degrees.
# sioc <ref.npz> <views> <render dir> <out.json> [--labels]
#   SIOC = mean rendered value over scene pixels: --labels: eval_masks floor (170) + rest (255) (test views as they
#   are); otherwise pixels the reference surface covers (elevated views). Also the share of pixels above 0.1 / 0.5.

def sky_vote(ds: Path, X: np.ndarray, share: float):
    sp = ds / "sparse" / "0"
    cams = read_cameras(sp / "cameras.bin")
    frames = read_frames(sp / "images.bin")     # train_dataset sparse already leaves the test frames out
    from pipeline.sb.seedpts import _project     # noqa: E402  (read only)
    seen = np.zeros(len(X), np.int32)
    skyn = np.zeros(len(X), np.int32)
    used = 0
    for i, (name, R, t, _, cid) in enumerate(frames):
        sk = imread(ds / "sky_masks" / (name + ".png"), cv2.IMREAD_GRAYSCALE) \
            if (ds / "sky_masks" / (name + ".png")).is_file() else None
        if sk is None:
            continue
        used += 1
        h, w = sk.shape
        vv, uu, _, ok = _project(X, -R.T @ t, R, cams[cid], h, w)
        seen[ok] += 1
        skyn[ok] += sk[vv[ok], uu[ok]] > 127
        if i % 20 == 0:
            print(f"sky vote {i + 1}/{len(frames)}", flush=True)
    s = np.where(seen > 0, skyn / np.maximum(seen, 1), 0)
    return s > share, seen, used


def skypaint(ds: Path, model: Path, out: Path, share: float):
    """sky.ply: K white, rest black.  scene.ply beside it: K removed (opacity -30), rest white -- its render says
    where the scene itself is (alpha >= 0.5), independent of the sky splats, for views without labels."""
    hdr, d = read_ply(model)
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    kf = out.with_name("sky_class.npy")
    if kf.is_file():
        K, seen, used = np.load(kf), np.ones(len(X)), -1
    else:
        K, seen, used = sky_vote(ds, X, share)
    a = 1 / (1 + np.exp(-d["opacity"].astype(np.float64)))
    for nme in d.dtype.names:
        if nme.startswith("f_rest_"):
            d[nme] = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(kf, K)
    for c in range(3):
        d[f"f_dc_{c}"] = np.where(K, 0.5, -0.5) / C0
    with open(out, "wb") as f:
        f.write(hdr)
        f.write(d.tobytes())
    sc = d.copy()
    for c in range(3):
        sc[f"f_dc_{c}"] = 0.5 / C0
    sc["opacity"] = np.where(K, -30.0, sc["opacity"])
    with open(out.with_name("scene.ply"), "wb") as f:
        f.write(hdr)
        f.write(sc.tobytes())
    info = {"model": str(model), "sky_masks": str(ds / "sky_masks"), "frames_used": used, "share": share,
            "splats": len(d), "sky_splats": int(K.sum()), "sky_fraction": float(K.mean()),
            "sky_opacity_mass": float(a[K].sum() / a.sum()), "unseen": int((seen == 0).sum())}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))


def _quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def elevate(views: Path, ref: Path, out: Path, h: float, theta: float):
    r = np.load(ref)
    hc = float(r["cam_height"])
    vs = _views(views)
    up = np.mean([R[2] for n, R, _, _ in vs if n.endswith("_up.png")], 0)
    up /= np.linalg.norm(up)
    th = np.radians(theta)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    cam = vs[0][3]
    w, hh, f, _, cx, cy = cam
    (out / "sparse" / "0" / "cameras.txt").write_text(f"1 PINHOLE {int(w)} {int(hh)} {f} {f} {cx} {cy}\n")
    (out / "sparse" / "0" / "points3D.txt").write_text("")
    black = np.zeros((int(hh), int(w), 3), np.uint8)
    lines, k = [], 0
    for name, R, t, _ in vs:
        if name.split("_")[-1] not in ("front.png", "right.png", "left.png", "back.png"):
            continue
        C = -R.T @ t + h * hc * up
        fw, dn = R[2], R[1]
        R2 = np.stack([R[0], np.cos(th) * dn - np.sin(th) * fw, np.cos(th) * fw + np.sin(th) * dn])
        t2 = -R2 @ C
        q = _quat(R2)
        k += 1
        lines.append(f"{k} {q[0]} {q[1]} {q[2]} {q[3]} {t2[0]} {t2[1]} {t2[2]} 1 {name}\n\n")
        p = out / "images" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), black)
    (out / "sparse" / "0" / "images.txt").write_text("".join(lines))
    info = {"views": k, "h": h, "theta": theta, "lift": h * hc, "up": up.tolist()}
    (out / "elevate.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))


def sioc(views: Path, rdir: Path, out: Path, labels: bool, scene: Path | None):
    """scene pixels: --labels -> eval_masks 170/255; else the scene.ply render's value >= 0.5 (the model's own
    non-sky splats cover the pixel). (The reference-coverage discs were tried first and dropped: on 0022 14 % of
    them fell on sky-labelled pixels, which is where the white is.)"""
    tot = {"sum": 0.0, "px": 0, "gt10": 0, "gt50": 0}
    per_view = {}
    for name, R, t, cam in _views(views):
        img = cv2.imread(str(rdir / "render" / name), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"missing {name}")
        W = img.astype(np.float32).mean(2) / 255
        if labels:
            lab = cv2.imread(str(views / "eval_masks" / name), cv2.IMREAD_GRAYSCALE)
            sel = (lab == 170) | (lab == 255)
        else:
            sc = cv2.imread(str(scene / "render" / name), cv2.IMREAD_GRAYSCALE)
            sel = sc.astype(np.float32) / 255 >= 0.5
        n = int(sel.sum())
        if not n:
            continue
        v = W[sel]
        tot["sum"] += float(v.sum()); tot["px"] += n
        tot["gt10"] += int((v > 0.1).sum()); tot["gt50"] += int((v > 0.5).sum())
        pv = per_view.setdefault(name.split("_")[0], {"sum": 0.0, "px": 0})
        pv["sum"] += float(v.sum()); pv["px"] += n
    res = {"render": str(rdir), "views": str(views), "scene": "labels 170+255" if labels else f"scene render {scene}",
           "SIOC": tot["sum"] / max(tot["px"], 1), "share_gt10": tot["gt10"] / max(tot["px"], 1),
           "share_gt50": tot["gt50"] / max(tot["px"], 1), "px": tot["px"],
           "per_view": {k: v["sum"] / max(v["px"], 1) for k, v in per_view.items()}}
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_view"}))


def skydist(ds: Path, model: Path, kfile: Path, out: Path, up_from: Path):
    """How near the sky class sits compared with the subjects in the same direction (cause of SIOC).
    Per sky splat: nearest training camera c, horizontal azimuth bin (10 deg) of p - c. Subject distance D(c, bin) =
    p90 distance of the SfM points (train_dataset points3D) in that bin from c. r = |p - c| / D. r < 1: the 'sky'
    is nearer than the subjects behind which it should lie. Opacity-weighted shares and quantiles."""
    sp = ds / "sparse" / "0"
    frames = read_frames(sp / "images.bin")
    C = np.array([-R.T @ t for _, R, t, _, _ in frames])
    _, Xs, _, _ = pe.read_points(sp / "points3D.bin")
    up = np.array(json.loads((up_from / "elevate.json").read_text())["up"])
    e1 = np.cross(up, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    NB = 36

    def az(v):
        return ((np.arctan2(v @ e2, v @ e1) + np.pi) / (2 * np.pi) * NB).astype(int) % NB

    D = np.full((len(C), NB), np.nan)
    for i, c in enumerate(C):
        v = Xs - c
        b, dist = az(v), np.linalg.norm(v, axis=1)
        for k in range(NB):
            s = dist[b == k]
            if len(s) >= 20:
                D[i, k] = np.percentile(s, 90)
    hdr, d = read_ply(model)
    K = np.load(kfile)
    P = np.stack([d["x"], d["y"], d["z"]], 1)[K].astype(np.float64)
    a = 1 / (1 + np.exp(-d["opacity"][K].astype(np.float64)))
    dc, ci = cKDTree(C).query(P)
    Dk = D[ci, az(P - C[ci])]
    ok = np.isfinite(Dk)
    r, w = dc[ok] / Dk[ok], a[ok]
    o = np.argsort(r); cw = np.cumsum(w[o]) / w.sum()
    qs = {f"p{int(q * 100)}": float(r[o][np.searchsorted(cw, q)]) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    res = {"model": str(model), "sky_splats": int(K.sum()), "with_subject_ref": int(ok.sum()),
           "subject_D_median": float(np.nanmedian(D)), "r_quantiles_opacity_weighted": qs,
           "share_r_lt_1": float(w[r < 1].sum() / w.sum()), "share_r_lt_2": float(w[r < 2].sum() / w.sum()),
           "share_r_lt_5": float(w[r < 5].sum() / w.sum()),
           "hist": np.histogram(np.log10(np.clip(r, 1e-2, 1e3)), bins=50, range=(-2, 3), weights=w)[0].tolist()}
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "hist"}))


DLO, DHI = 0.1, 3000.0      # distance paint range, in camera heights (log scale over 8 bits: ~4 % a step)


def distpaint(ref: Path, model: Path, out: Path):
    """Grey = log distance of each splat to the nearest training camera (camera heights, DLO..DHI). Rendered and
    divided by alpha it gives the expected distance per pixel; test cameras sit on the training path, so it stands
    in for the view depth."""
    r = np.load(ref)
    hc = float(r["cam_height"])
    hdr, d = read_ply(model)
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    dc, _ = cKDTree(r["cams"]).query(X)
    v = np.clip(np.log(np.maximum(dc / hc, DLO) / DLO) / np.log(DHI / DLO), 0, 1)
    for c in range(3):
        d[f"f_dc_{c}"] = (v - 0.5) / C0
    for nme in d.dtype.names:
        if nme.startswith("f_rest_"):
            d[nme] = 0
    with open(out, "wb") as f:
        f.write(hdr)
        f.write(d.tobytes())
    print(json.dumps({"model": str(model), "cam_height": hc, "dist_median_hc": float(np.median(dc / hc))}))


def skydepth(ref: Path, views: Path, rdir: Path, out: Path):
    """In the test views (the PSNR ones): sky-labelled pixels (85) the model fills (alpha >= 0.5) vs the subject
    pixels (170/255) of the same view. Per view D = p90 subject distance; per sky pixel r = its distance / D.
    r near 1 or below: the 'sky' sits as near as the subjects it should lie behind."""
    hc = float(np.load(ref)["cam_height"])
    rs, far, per = [], [], {}
    vs = _views(views)
    up = np.mean([R[2] for n, R, _, _ in vs if n.endswith("_up.png")], 0)
    up /= np.linalg.norm(up)
    lifts, guar = [], []
    for name, R, t, cam in vs:
        lab = cv2.imread(str(views / "eval_masks" / name), cv2.IMREAD_GRAYSCALE)
        g = cv2.imread(str(rdir / "render" / name), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        a = cv2.imread(str(rdir / "alpha" / name), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        ok = a >= 0.5
        dist = DLO * np.exp(np.clip(g / np.maximum(a, 1e-3), 0, 1) * np.log(DHI / DLO))      # camera heights
        sub = ok & ((lab == 170) | (lab == 255))
        sky = ok & (lab == 85)
        per.setdefault("_sky_all", 0); per["_sky_all"] += int((lab == 85).sum())
        if sub.sum() < 500 or sky.sum() < 500:
            continue
        D = np.percentile(dist[sub], 90)
        r = dist[sky] / D
        rs.append(r)
        far.append(dist[sky] >= 0.9 * DHI)
        # occlusion lift: the splat drops below the horizon once the camera rises past d*sin(phi); it then must
        # cover something if its horizontal distance d*cos(phi) is inside the subjects' range D of this view.
        w, h, f, _, cx, cy = cam
        vv, uu = np.nonzero(sky)
        dirs = np.stack([(uu - cx) / f, (vv - cy) / f, np.ones(len(uu))], 1)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        sphi = (dirs @ R) @ up
        ds = dist[sky]
        lift = ds * sphi
        lifts.append(lift)
        guar.append(ds * np.sqrt(np.maximum(1 - sphi ** 2, 0)) < D)
        per[name] = {"D_hc": float(D), "sky_median_hc": float(np.median(dist[sky])), "r_median": float(np.median(r)),
                     "sky_px": int(sky.sum())}
    sky_all = per.pop("_sky_all")
    r = np.concatenate(rs)
    L, G = np.concatenate(lifts), np.concatenate(guar)
    occl = {f"lift_le_{x}hc": float(((L <= x) & G).sum() / max(sky_all, 1)) for x in (0.5, 1, 2, 3, 5, 10)}
    res = {"render": str(rdir), "faces": len(per), "sky_px": int(len(r)), "sky_filled_share": len(r) / max(sky_all, 1),
           "r_quantiles": {f"p{q}": float(np.percentile(r, q)) for q in (10, 25, 50, 75, 90)},
           "share_r_lt_1": float((r < 1).mean()), "share_r_lt_2": float((r < 2).mean()),
           "share_r_lt_5": float((r < 5).mean()), "share_at_range_top": float(np.concatenate(far).mean()),
           "D_median_hc": float(np.median([p["D_hc"] for p in per.values()])),
           "lift_quantiles_hc": {f"p{q}": float(np.percentile(L[G], q)) for q in (10, 50, 90)} if G.any() else {},
           "guaranteed_occluders_by_lift": occl,     # share of ALL sky-labelled px that must occlude by that lift
           "per_face": per}
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_face"}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ref"); a.add_argument("dataset"); a.add_argument("out")
    b = sub.add_parser("split"); b.add_argument("ref"); b.add_argument("model"); b.add_argument("out")
    b.add_argument("--k", type=float, default=0.1)
    c = sub.add_parser("score"); c.add_argument("ref"); c.add_argument("views"); c.add_argument("render")
    c.add_argument("out")
    e = sub.add_parser("skypaint"); e.add_argument("dataset"); e.add_argument("model"); e.add_argument("out")
    e.add_argument("--share", type=float, default=0.5)
    g = sub.add_parser("elevate"); g.add_argument("views"); g.add_argument("ref"); g.add_argument("out")
    g.add_argument("--h", type=float, default=1.0); g.add_argument("--theta", type=float, default=15.0)
    s = sub.add_parser("sioc"); s.add_argument("views"); s.add_argument("render")
    s.add_argument("out"); s.add_argument("--labels", action="store_true"); s.add_argument("--scene")
    sd = sub.add_parser("skydist"); sd.add_argument("dataset"); sd.add_argument("model"); sd.add_argument("kfile")
    sd.add_argument("out"); sd.add_argument("upfrom")
    dp = sub.add_parser("distpaint"); dp.add_argument("ref"); dp.add_argument("model"); dp.add_argument("out")
    sk = sub.add_parser("skydepth"); sk.add_argument("ref"); sk.add_argument("views"); sk.add_argument("render")
    sk.add_argument("out")
    x = ap.parse_args()
    if x.cmd == "distpaint":
        distpaint(Path(x.ref), Path(x.model), Path(x.out)); return
    if x.cmd == "skydepth":
        skydepth(Path(x.ref), Path(x.views), Path(x.render), Path(x.out)); return
    if x.cmd == "skydist":
        skydist(Path(x.dataset), Path(x.model), Path(x.kfile), Path(x.out), Path(x.upfrom))
        return
    if x.cmd == "ref":
        build_ref(Path(x.dataset), Path(x.out))
    elif x.cmd == "split":
        split(Path(x.ref), Path(x.model), Path(x.out), x.k)
    elif x.cmd == "skypaint":
        skypaint(Path(x.dataset), Path(x.model), Path(x.out), x.share)
    elif x.cmd == "elevate":
        elevate(Path(x.views), Path(x.ref), Path(x.out), x.h, x.theta)
    elif x.cmd == "sioc":
        sioc(Path(x.views), Path(x.render), Path(x.out), x.labels, Path(x.scene) if x.scene else None)
    else:
        score(Path(x.ref), Path(x.views), Path(x.render), Path(x.out))


if __name__ == "__main__":
    main()
