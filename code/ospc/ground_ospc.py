r"""Ground OSPC (paper eq. 1): ground pixels' weighted inverse-distance offset from the reference surface.

  masks <ref.npz> <views> <out_dir>
      Per test face: U = ground pixels (eval_masks 170) the reference covers (confident voxels drawn as discs of
      their own size, eval_shell.coverage). Writes <out_dir>/<face>.png (255 on U: the --splat-weights map) and
      <out_dir>/_refdist/<face>.npy, the reference distance per pixel (nearest voxel disc, camera centre to voxel
      centre; inf where none).
  score <ref.npz> <views> <render dir> <model.ply> <out.json> [--theta 30] [--k 0.1] [--tol hc|cam]
      <render dir> from Spirula render --splat-weights <masks out_dir>: splat_id / splat_w per face, W_i = sum over
      U of alpha*T. Splats split as eval_shell.split, but the local plane uses only the 8 nearest confident voxels
      whose normal is within theta_n of the nearest one's. Per face and splat: r_i = |mu_i - C|,
      d_i = distance along the line of sight through mu_i to the splat's own local plane (--dref plane, default;
      --dref map: the refdist map at the pixel mu_i projects to, which reads near discs on grazing ground),
      c_i = 1/r_i - 1/d_i (signed: + nearer than the surface).
        e_F = sum W c over front splats with c > 0, e_B = sum W (-c) over behind splats with c < 0
        OSPC_gnd = h_c (e_F + e_B) / |U|   (also the F and B parts)
      Front splats with c <= 0 and behind splats with c >= 0 (normal and line of sight disagree) are left out and
      their weight reported (mismatch); so are front/behind splats with no reference distance at their pixel.
      Tolerance: a splat is on the surface when |signed distance| <= k x h_c (--tol hc, the paper's text), at least
      one voxel. --tol cam uses k x the distance to the nearest training camera instead (earlier numbers).
      Shares over U: F, G (shell), B, unref, empty (1 - sum W / |U|), all from the same W.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from sky_ospc import ply_means, views  # noqa: E402

CONF = 0.8
C0 = 0.28209479177387814


def refdist_map(q, vox, R, C, cam):
    """Nearest reference distance per pixel; voxels drawn as discs of their own projected size (1..60 px)."""
    w, h, f, _, cx, cy = cam
    w, h = int(w), int(h)
    x = (q - C) @ R.T
    z = x[:, 2]
    dist = np.linalg.norm(q - C, axis=1)
    ok = z > 1e-6
    x, z, dist = x[ok], z[ok], dist[ok]
    u, v = f * x[:, 0] / z + cx, f * x[:, 1] / z + cy
    rad = np.clip(f * vox / z, 1, 60)
    ok = (u >= -rad) & (u < w + rad) & (v >= -rad) & (v < h + rad)
    u, v, rad, dist = u[ok], v[ok], rad[ok], dist[ok]
    out = np.full((h, w), np.inf, np.float32)
    for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 61)):
        sel = (rad >= lo) & (rad < hi)
        if not sel.any():
            continue
        b = np.full((h, w), np.inf, np.float32)
        uu, vv = np.clip(u[sel].astype(int), 0, w - 1), np.clip(v[sel].astype(int), 0, h - 1)
        np.minimum.at(b, (vv, uu), dist[sel].astype(np.float32))
        r = int(np.ceil(hi))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        big = np.float32(1e30)
        e = cv2.erode(np.where(np.isfinite(b), b, big), k)          # min filter
        out = np.minimum(out, np.where(e >= big, np.inf, e))
    return out


def masks(ref: Path, vdir: Path, out: Path):
    r = np.load(ref)
    conf = r["res"] >= CONF
    q, vox = r["q"][conf].astype(np.float64), float(r["voxel"])
    V = views(vdir)
    n_u = 0
    for name, (R, C, cam) in V.items():
        lab = cv2.imread(str(vdir / "eval_masks" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        rd = refdist_map(q, vox, R, C, cam)
        U = (lab == 170) & np.isfinite(rd)
        (out / Path(name).parent).mkdir(parents=True, exist_ok=True)
        (out / "_refdist" / Path(name).parent).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / (name + ".png")), (U * 255).astype(np.uint8))
        np.save(out / "_refdist" / (name + ".npy"), rd)
        n_u += int(U.sum())
    print(json.dumps({"faces": len(V), "U_px": n_u, "out": str(out)}))


def classify(X, ref: Path, theta: float, k: float, tol: str = "hc"):
    r = np.load(ref)
    conf = r["res"] >= CONF
    q, nrm = r["q"][conf].astype(np.float64), r["n"][conf].astype(np.float64)
    vox = float(r["voxel"])
    dcam, _ = cKDTree(r["cams"]).query(X)
    dist, idx = cKDTree(q).query(X, k=8, workers=-1)
    NN = nrm[idx]
    wgt = (np.einsum("ijk,ik->ij", NN, NN[:, 0]) >= np.cos(np.radians(theta))).astype(np.float64)
    qm = (q[idx] * wgt[..., None]).sum(1) / wgt.sum(1, keepdims=True)
    nm = (NN * wgt[..., None]).sum(1)
    nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-9)
    v = X - qm
    s = np.einsum("ij,ij->i", v, nm)
    lat = np.sqrt(np.maximum(np.einsum("ij,ij->i", v, v) - s * s, 0))
    base = dcam if tol == "cam" else float(r["cam_height"])
    delta = np.maximum(k * base, vox)
    unref = (dist[:, 0] > np.maximum(dcam, 4 * vox)) | (lat > np.maximum(2 * delta, 4 * vox))
    cls = np.where(unref, 3, np.where(np.abs(s) <= delta, 1, np.where(s > 0, 0, 2))).astype(np.int8)
    return cls, qm, nm


def score(ref: Path, vdir: Path, rdir: Path, model: Path, out: Path, theta: float, k: float, mdir: Path | None,
          dref: str = "plane", tol: str = "hc"):
    hc = float(np.load(ref)["cam_height"])
    mu = ply_means(model)
    cls, qm, nm = classify(mu, ref, theta, k, tol)
    V = views(vdir)
    names = sorted(p.relative_to(rdir / "splat_id").with_suffix("").as_posix()
                   for p in (rdir / "splat_id").rglob("*.npy"))
    keys = ["U_px", "W", "F", "G", "B", "unref", "eF", "eB", "mismatch_F", "mismatch_B", "nodist"]
    tot = dict.fromkeys(keys, 0.0)
    per_view = {}
    for n in names:
        R, C, (w, h, f, _, cx, cy) = V[n]
        U = cv2.imread(str((mdir or Path()) / (n + ".png")), cv2.IMREAD_GRAYSCALE) if mdir else None
        rd = np.load((mdir / "_refdist" / (n + ".npy")) if mdir else None)
        ids = np.load(rdir / "splat_id" / (n + ".npy"))
        W = np.load(rdir / "splat_w" / (n + ".npy")).astype(np.float64)
        X = mu[ids] - C
        r = np.linalg.norm(X, axis=1)
        xc = X @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.floor(f * xc[:, 0] / xc[:, 2] + cx).astype(np.int64)
            v = np.floor(f * xc[:, 1] / xc[:, 2] + cy).astype(np.int64)
        inside = (xc[:, 2] > 0) & (u >= 0) & (u < int(w)) & (v >= 0) & (v < int(h))
        d = np.full(len(ids), np.inf)
        if dref == "map":
            d[inside] = rd[v[inside], u[inside]]
        else:   # where the splat's line of sight meets the splat's own local plane
            dirn = X / r[:, None]
            den = np.einsum("ij,ij->i", dirn, nm[ids])
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.einsum("ij,ij->i", qm[ids] - C, nm[ids]) / den
            d = np.where((t > 0) & np.isfinite(t), t, np.inf)
        c = np.where(np.isfinite(d), 1 / r - 1 / d, np.nan)
        cl = cls[ids]
        F, B = cl == 0, cl == 2
        ok = np.isfinite(c)
        rec = {"U_px": float((U > 0).sum()), "W": W.sum(),
               "F": W[F].sum(), "G": W[cl == 1].sum(), "B": W[B].sum(), "unref": W[cl == 3].sum(),
               "eF": (W * c)[F & ok & (c > 0)].sum(), "eB": (W * -c)[B & ok & (c < 0)].sum(),
               "mismatch_F": W[F & ok & (c <= 0)].sum(), "mismatch_B": W[B & ok & (c >= 0)].sum(),
               "nodist": W[(F | B) & ~ok].sum()}
        for kk in keys:
            tot[kk] += float(rec[kk])
        pv = per_view.setdefault(n.rsplit("_", 1)[0], dict.fromkeys(keys, 0.0))
        for kk in keys:
            pv[kk] += float(rec[kk])

    def summary(a):
        px = max(a["U_px"], 1)
        return {"U_px": int(a["U_px"]), "OSPC_gnd": hc * (a["eF"] + a["eB"]) / px,
                "OSPC_gnd_F": hc * a["eF"] / px, "OSPC_gnd_B": hc * a["eB"] / px,
                "share_F": a["F"] / px, "share_G": a["G"] / px, "share_B": a["B"] / px,
                "share_unref": a["unref"] / px, "share_empty": 1 - a["W"] / px,
                "share_mismatch": (a["mismatch_F"] + a["mismatch_B"]) / px, "share_nodist": a["nodist"] / px}

    res = {"model": str(model), "render": str(rdir), "ref": str(ref), "theta_n": theta, "k": k, "tol": tol, "d_ref": dref,
           "cam_height": hc,
           **summary(tot), "per_view": {kk: summary(vv) for kk, vv in per_view.items()}}
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in res.items() if kk != "per_view"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("masks")
    m.add_argument("ref"); m.add_argument("views"); m.add_argument("out")
    s = sp.add_parser("score")
    s.add_argument("ref"); s.add_argument("views"); s.add_argument("render"); s.add_argument("model"); s.add_argument("out")
    s.add_argument("--masks", required=True); s.add_argument("--theta", type=float, default=30.0)
    s.add_argument("--k", type=float, default=0.1)
    s.add_argument("--tol", choices=["hc", "cam"], default="hc",
                   help="tolerance k x camera height (hc) or k x distance to the nearest training camera (cam)")
    s.add_argument("--dref", choices=["plane", "map"], default="plane")
    a = ap.parse_args()
    if a.cmd == "masks":
        masks(Path(a.ref), Path(a.views), Path(a.out))
    else:
        score(Path(a.ref), Path(a.views), Path(a.render), Path(a.model), Path(a.out), a.theta, a.k, Path(a.masks), a.dref, a.tol)
