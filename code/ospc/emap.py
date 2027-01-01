r"""e map: per pixel h_c * e(u) for one test position, sky and ground in one panorama.

  ply <model.ply> <ref.npz> <views> <pos e.g. cam0/00011> <out_dir> [--theta 30] [--k 0.1] [--tol hc|cam]
      Every splat painted with its own value, one PLY per region (colour = per-splat value, so a render
      composites sum_i w_i(u) v_i at each pixel):
        sky.ply  v_i = h_c / r_i                        (r_i = |mu_i - C|, C = the position's centre)
        gnd.ply  v_i = h_c * c_i for front splats with c_i > 0, h_c * (-c_i) for behind splats with c_i < 0,
                 0 otherwise (shell, unreferenced, mismatched), c_i as ground_ospc.score --dref plane.
      An 8-bit channel is too coarse for one scale, so R, G, B carry v, 8 v, 64 v. Also writes
      <out_dir>/wmask: a weight map per view (255 on this position's faces, 0 elsewhere) for --splat-weights.
  map <views> <out_dir> <render_sky> <render_gnd> <masks_sky> <masks_gnd> <pos> <out.png> [vmin vmax]
      Decodes each face (finest channel that agrees with the coarser one), keeps sky values on masks_sky and
      ground values on masks_gnd (U), checks the sums against sum_i W_i v_i from the renders' splat_w (written to
      out.json), and draws the panorama (azimuth x elevation, -90..90) on the dimmed test photo, log colour scale.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sky_ospc import basis, ply_means, views  # noqa: E402
from ground_ospc import classify  # noqa: E402

SCALES = (1.0, 8.0, 64.0)
SH0 = 0.28209479177387814
KEEP = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3"]


def read_ply(p: Path):
    with open(p, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        data = np.frombuffer(f.read(n * 4 * len(props)), dtype="<f4").reshape(n, len(props))
    return data[:, [props.index(k) for k in KEEP]].copy()


def write_ply(p: Path, d: np.ndarray):
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(d)
    head += "".join("property float %s\n" % k for k in KEEP) + "end_header\n"
    with open(p, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(np.ascontiguousarray(d, dtype="<f4").tobytes())


def pos_faces(V, pos):
    return sorted(n for n in V if n.rsplit("_", 1)[0] == pos)


def splat_values(model: Path, ref: Path, C, theta, k, tol):
    hc = float(np.load(ref)["cam_height"])
    mu = ply_means(model)
    X = mu - C
    r = np.linalg.norm(X, axis=1)
    cls, qm, nm = classify(mu, ref, theta, k, tol)
    dirn = X / r[:, None]
    den = np.einsum("ij,ij->i", dirn, nm)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.einsum("ij,ij->i", qm - C, nm) / den
    d = np.where((t > 0) & np.isfinite(t), t, np.inf)
    c = np.where(np.isfinite(d), 1 / r - 1 / d, np.nan)
    ok = np.isfinite(c)
    g = np.zeros(len(mu))
    F, B = (cls == 0) & ok & (c > 0), (cls == 2) & ok & (c < 0)
    g[F], g[B] = c[F], -c[B]
    return hc, hc / r, hc * g, F, B


def make_ply(a):
    V = views(Path(a.views))
    faces = pos_faces(V, a.pos)
    C = V[faces[0]][1]
    hc, vs, vg, F, B = splat_values(Path(a.model), Path(a.ref), C, a.theta, a.k, a.tol)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    base = read_ply(Path(a.model))
    for name, v in (("sky", vs), ("gnd", vg)):
        d = base.copy()
        for ch, s in enumerate(SCALES):
            d[:, 3 + ch] = (v * s - 0.5) / SH0
        write_ply(out / f"{name}.ply", d)
    for n in V:   # the trainer wants a weight map for every view: 255 on this position's faces, 0 elsewhere
        p = out / "wmask" / (n + ".png"); p.parent.mkdir(parents=True, exist_ok=True)
        w, h = int(V[n][2][0]), int(V[n][2][1])
        cv2.imwrite(str(p), np.full((h, w), 255 if n in faces else 0, np.uint8))
    np.savez_compressed(out / "values.npz", sky=vs.astype(np.float32), gnd=vg.astype(np.float32), F=F, B=B,
                        C=C, hc=hc)
    print(json.dumps({"faces": faces, "hc": hc, "F": int(F.sum()), "B": int(B.sum()), "out": str(out)}))


def decode(img):
    """img: BGR uint8 render. Channels R, G, B = v, 8v, 64v (clipped). Finest unsaturated channel that agrees."""
    ch = [img[..., 2].astype(np.float64) / 255, img[..., 1].astype(np.float64) / 255, img[..., 0].astype(np.float64) / 255]
    v = ch[0] / SCALES[0]
    for i in (1, 2):
        fine = ch[i] / SCALES[i]
        use = (ch[i] < 250 / 255) & (np.abs(fine - v) <= 1.5 / 255 / SCALES[i - 1])
        v = np.where(use, fine, v)
    return v


def make_map(a):
    vdir, out = Path(a.views), Path(a.out)
    V = views(vdir)
    faces = pos_faces(V, a.pos)
    vals = np.load(out / "values.npz")
    vsky, vgnd = vals["sky"].astype(np.float64), vals["gnd"].astype(np.float64)
    check, per = {}, {}
    E = {}
    for reg, rdir, mdir, vv in (("sky", Path(a.render_sky), Path(a.masks_sky), vsky),
                                ("gnd", Path(a.render_gnd), Path(a.masks_gnd), vgnd)):
        s_map, s_w, px = 0.0, 0.0, 0
        for n in faces:
            img = cv2.imread(str(rdir / "render" / (n + ".png")), cv2.IMREAD_COLOR)
            m = cv2.imread(str(mdir / (n + ".png")), cv2.IMREAD_GRAYSCALE)
            if img is None or m is None:
                continue
            m = m > 0
            e = decode(img)
            E.setdefault(n, {})[reg] = np.where(m, e, np.nan)
            s_map += float(e[m].sum()); px += int(m.sum())
            sid = Path(a.ref_render[reg]) / "splat_id" / (n + ".npy") if a.ref_render.get(reg) else None
            if sid is not None and sid.exists():
                ids = np.load(sid); W = np.load(Path(a.ref_render[reg]) / "splat_w" / (n + ".npy")).astype(np.float64)
                s_w += float((W * vv[ids]).sum())
        check[reg] = {"px": px, "mean_map": s_map / max(px, 1), "mean_splat_w": s_w / max(px, 1) if s_w else None,
                      "ratio": (s_map / s_w) if s_w else None}

    up = V[[n for n in faces if n.endswith("_up")][0]][0][2]
    up = up / np.linalg.norm(up)
    e1, e2 = basis(up)
    W_ = a.width; Hp = W_ // 2
    az = (np.arange(W_) + 0.5) / W_ * 2 * np.pi - np.pi
    el = np.deg2rad(90.0 - (np.arange(Hp) + 0.5) / Hp * 180.0)
    A, El = np.meshgrid(az, el)
    d = (np.cos(El) * np.cos(A))[..., None] * e1 + (np.cos(El) * np.sin(A))[..., None] * e2 + np.sin(El)[..., None] * up
    photo = np.full((Hp, W_, 3), 40, np.uint8)
    val = np.full((Hp, W_), np.nan)
    covered = np.zeros((Hp, W_), bool)
    blur = np.zeros((Hp, W_), bool)
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    for n in faces:
        R, C, (w, h, f, _, cx, cy) = V[n]
        c = d @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            mx = (f * c[..., 0] / c[..., 2] + cx - 0.5).astype(np.float32)
            my = (f * c[..., 1] / c[..., 2] + cy - 0.5).astype(np.float32)
        inside = (c[..., 2] > 0) & (mx >= -0.5) & (mx < w - 0.5) & (my >= -0.5) & (my < h - 0.5) & ~covered
        if not inside.any():
            continue
        img = cv2.imread(str(vdir / "images" / (n + ".png")))
        warped = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        # black outside of the fisheye circle: the image disc is convex, so keep only the convex hull of lit pixels
        ys, xs = np.nonzero(img.max(2) > 12)
        disc = np.zeros(img.shape[:2], np.uint8)
        if len(xs):
            cv2.fillConvexPoly(disc, cv2.convexHull(np.c_[xs, ys].astype(np.int32)), 1)
            disc = cv2.erode(disc, np.ones((5, 5), np.uint8))
        inside &= cv2.remap(disc, mx, my, cv2.INTER_NEAREST) > 0
        photo[inside] = warped[inside]
        ev = np.nanmax(np.stack([E.get(n, {}).get("sky", np.full((int(h), int(w)), np.nan)),
                                 E.get(n, {}).get("gnd", np.full((int(h), int(w)), np.nan))]), 0) \
            if n in E else np.full((int(h), int(w)), np.nan)
        val[inside] = cv2.remap(ev.astype(np.float32), mx, my, cv2.INTER_NEAREST)[inside]
        lab = cv2.imread(str(vdir / "eval_masks" / (n + ".png")), cv2.IMREAD_GRAYSCALE)
        fm = np.zeros(img.shape[:2], np.uint8)
        for (bx, by, bw, bh) in casc.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(24, 24)):
            if lab[by + bh // 2, bx + bw // 2] == 85:
                continue
            px_, py_ = int(bw * 0.3), int(bh * 0.4)
            fm[max(by - py_, 0):by + bh + py_, max(bx - px_, 0):bx + bw + px_] = 1
        fm |= (lab == 0).astype(np.uint8)          # people / equipment mask: always pixelated
        blur |= inside & (cv2.remap(fm, mx, my, cv2.INTER_NEAREST) > 0)
        covered |= inside

    ramp = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_INFERNO)[:, 0]
    vis = (photo * 0.35).astype(np.uint8)
    has = np.isfinite(val)
    lo, hi = np.log10(a.vmin), np.log10(a.vmax)
    s = np.clip((np.log10(np.maximum(val[has], 1e-12)) - lo) / (hi - lo), 0, 1)
    shown = val[has] >= a.vmin
    col = ramp[(s * 255).astype(np.uint8)]
    sub = vis[has]
    sub[shown] = col[shown]
    sub[~shown] = (sub[~shown] * 0.6 + np.array([90, 60, 30]) * 0.4).astype(np.uint8)   # measured, below vmin
    vis[has] = sub
    vis[~covered] = (232, 232, 232)               # no test photo here (outside the fisheye / unused faces)
    # people / equipment (label 0, also the dark outside of the fisheye) and detected faces: 24 px mosaic, per pixel
    mos = cv2.resize(cv2.resize(vis, (W_ // 24, Hp // 24), interpolation=cv2.INTER_AREA), (W_, Hp),
                     interpolation=cv2.INTER_NEAREST)
    pm = blur & ~has
    vis[pm] = mos[pm]
    nb = int(pm.any()) + 1
    bar = np.full((70, W_, 3), 255, np.uint8)
    x0, x1 = 40, W_ // 3
    for i in range(x0, x1):
        bar[10:40, i] = ramp[int((i - x0) / (x1 - x0) * 255)]
    for tv in np.arange(np.ceil(lo), np.floor(hi) + 1):
        x = int(x0 + (tv - lo) / (hi - lo) * (x1 - x0))
        cv2.putText(bar, f"{10 ** tv:g}", (x - 20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(bar, "h_c * e  (log)", (x1 + 30, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    po = Path(a.png); po.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(po), np.vstack([vis, bar]))
    np.save(po.with_suffix(".npy"), val.astype(np.float32))
    res = {"pos": a.pos, "faces": faces, "check": check, "vmin": a.vmin, "vmax": a.vmax,
           "pano": [W_, Hp], "people_regions_pixelated": int(nb - 1)}
    po.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("ply")
    p.add_argument("model"); p.add_argument("ref"); p.add_argument("views"); p.add_argument("pos"); p.add_argument("out")
    p.add_argument("--theta", type=float, default=30.0); p.add_argument("--k", type=float, default=0.1)
    p.add_argument("--tol", choices=["hc", "cam"], default="hc")
    m = sp.add_parser("map")
    m.add_argument("views"); m.add_argument("out"); m.add_argument("render_sky"); m.add_argument("render_gnd")
    m.add_argument("masks_sky"); m.add_argument("masks_gnd"); m.add_argument("pos"); m.add_argument("png")
    m.add_argument("--ref-sky", default=None, help="render dir with splat_id/splat_w over masks_sky (check)")
    m.add_argument("--ref-gnd", default=None, help="render dir with splat_id/splat_w over masks_gnd (check)")
    m.add_argument("--vmin", type=float, default=1e-4); m.add_argument("--vmax", type=float, default=1.0)
    m.add_argument("--width", type=int, default=2048)
    a = ap.parse_args()
    if a.cmd == "ply":
        make_ply(a)
    else:
        a.ref_render = {"sky": a.ref_sky, "gnd": a.ref_gnd}
        make_map(a)
