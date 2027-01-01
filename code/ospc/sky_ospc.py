r"""Sky OSPC (paper eq. 1 with d = inf) and its occluding share (appendix eq. S5).

  masks <views> <out_dir>
      Sky pixels of every test face (eval_masks 85) as 255: the --splat-weights map of the sky render.
  score <views> <render dir> <model.ply> <ref.npz> <out.json> [--maps <dir>]
      <render dir>: spirula render --depth 1 --splat-weights <masks out_dir>.
      ospc_sky = h_c * sum_i W_i / r_i / |M_sky|; occ_at / occ_area_T9 = the occluding share, as follows.

Per test position (the faces <pos>_<face> sharing one centre):
  skyline: per column x of every side face (front/left/right/back), the first subject pixel (labels 170/255)
           right below the column's sky (label 85); its distance is the nearest median depth among the subject
           pixels from there down BELOW pixels. This gives the subject point's horizontal distance H, height Y
           and azimuth (relative to the camera centre, up = mean optical axis of the up faces). The columns of
           all side faces go into one azimuth table (NA bins, highest skyline per bin, gaps of <= GAP bins
           filled from the nearest column).
  splats:  every face's sky splats (splat_id / splat_w rendered with the sky mask as weight map, up faces
           included), each with centre mu_i, horizontal distance h_i, height y_i, azimuth a_i. Raising the
           camera keeps a_i, so the splat is judged against the skyline at a_i whatever face its centre is in.
  onset:   the splat drops below the skyline subject once (y - Delta) / h <= (Y - Delta) / H, i.e. at
               Delta*_i = (H y - h Y) / (H - h)        if h < H     (exact, not first order)
               Delta*_i = inf                          if h >= H    (behind the subject: never occludes)
           A centre already at or under the skyline is an edge splat of the subject (Delta* = nan, apart).
  share:   occ(Delta) = sum_i W_i [Delta*_i <= Delta] / |M_sky|   over all faces' sky pixels.
Delta in camera heights (ref npz cam_height). Also: sky weight at azimuths with no skyline (no side face
looks there, or sky down to the face edge) and in edge splats.
Writes a json summary and, per face, <out_dir>/<face>.npz with ids, W, Delta* (for maps)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SIDES = ("front", "left", "right", "back")
GRID = np.r_[0.0, np.logspace(-2, 2, 41)]          # camera heights
REPORT = [0.1, 0.3, 1.0, 3.0, 10.0]
BELOW = 2      # read the subject's distance down to this many pixels under the skyline (edge pixels mix in sky)
NA = 2048      # azimuth bins (0.18 deg; a 90 deg, 1024 px face has 0.09 deg columns at its centre)
GAP = 3        # fill azimuth gaps up to this many bins from the nearest column


def ply_means(p: Path):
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
    return data[:, [props.index("x"), props.index("y"), props.index("z")]].astype(np.float64)


def views(vdir: Path):
    cams = {}
    for line in (vdir / "sparse/0/cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            t = line.split()
            cams[int(t[0])] = tuple(map(float, t[2:8]))
    out = {}
    for line in (vdir / "sparse/0/images.txt").read_text().splitlines():
        t = line.split()
        if not line or line.startswith("#") or len(t) != 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, t[1:8])
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        out[t[9][:-4]] = (R, -R.T @ np.array([tx, ty, tz]), cams[int(t[8])])
    return out


def basis(up):
    e1 = np.cross(up, [0.0, 0.0, 1.0] if abs(up[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def azimuth_bin(v, up, e1, e2):
    a = np.arctan2(v @ e2, v @ e1)
    return ((a + np.pi) / (2 * np.pi) * NA).astype(int) % NA


def skyline_columns(lab, med, R, cam):
    """Per column: ok, and the skyline subject point relative to the camera centre (world axes).
    The distance is the nearest median depth (transmittance crosses 1/2) among the subject pixels from the
    first subject pixel down BELOW pixels, so the far sky splats blended into the edge pixel do not push the
    subject back."""
    w, h, f, _, cx, cy = cam
    H_, W_ = lab.shape
    sky, sub = lab == 85, (lab == 170) | (lab == 255)
    seen_sky = np.maximum.accumulate(sky, axis=0)
    cand = sub & np.vstack([np.zeros((1, W_), bool), seen_sky[:-1]])
    first = np.where(cand.any(0), np.argmax(cand, 0), -1)
    ok = (first >= 0) & sky.any(0)
    x = np.arange(W_)
    ys = np.maximum(first, 0)
    D = np.full(W_, np.inf)
    for k in range(BELOW + 1):
        yr = np.minimum(ys + k, H_ - 1)
        m = med[yr, x].astype(np.float64)
        D = np.where(sub[yr, x] & (m > 0), np.minimum(D, m), D)
    ok &= np.isfinite(D)
    d = np.stack([(x + 0.5 - cx) / f, (ys + 0.5 - cy) / f, np.ones(W_)], -1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return ok, (d @ R) * np.where(ok, D, 0)[:, None]


def azimuth_table(cols, up, e1, e2):
    """cols: list of (ok, v) per side face. Returns per azimuth bin: has, H, Y (highest skyline per bin)."""
    H = np.zeros(NA)
    Y = np.zeros(NA)
    tan = np.full(NA, -np.inf)
    for ok, v in cols:
        v = v[ok]
        y = v @ up
        hh = np.linalg.norm(v - y[:, None] * up, axis=1)
        b = azimuth_bin(v, up, e1, e2)
        t = y / np.maximum(hh, 1e-12)
        for bi, ti, hi, yi in zip(b, t, hh, y):
            if ti > tan[bi]:
                tan[bi], H[bi], Y[bi] = ti, hi, yi
    has = np.isfinite(tan)
    if has.any():
        idx = np.flatnonzero(has)
        ext = np.r_[idx - NA, idx, idx + NA]
        pos = np.searchsorted(ext, np.arange(NA))
        lo, hi_ = ext[np.clip(pos - 1, 0, len(ext) - 1)], ext[np.clip(pos, 0, len(ext) - 1)]
        near = np.where(np.arange(NA) - lo <= hi_ - np.arange(NA), lo, hi_)
        dist = np.abs(near - np.arange(NA))
        src = near % NA
        fill = ~has & (dist <= GAP)
        H[fill], Y[fill] = H[src[fill]], Y[src[fill]]
        has = has | fill
    return has, H, Y


def run(vdir: Path, rdir: Path, ply: Path, ref: Path, odir: Path):
    hc = float(np.load(ref)["cam_height"])
    mu = ply_means(ply)
    V = views(vdir)
    names = sorted(p.relative_to(rdir / "splat_id").with_suffix("").as_posix()
                   for p in (rdir / "splat_id").rglob("*.npy"))
    up = np.mean([V[n][0][2] for n in names if n.endswith("_up")], 0)
    up /= np.linalg.norm(up)
    e1, e2 = basis(up)
    odir.mkdir(parents=True, exist_ok=True)
    groups = {}
    for n in names:
        groups.setdefault(n.rsplit("_", 1)[0], []).append(n)
    sky_px, W_all, W_noline, W_edge, W_inv = 0, 0.0, 0.0, 0.0, 0.0   # W_inv: sum W_i / r_i
    az_cover = []
    curve = np.zeros(len(GRID))
    per_face = {}
    for pos, faces in groups.items():
        cols = []
        for n in faces:
            if n.rsplit("_", 1)[1] in SIDES:
                R, C, cam = V[n]
                lab = cv2.imread(str(vdir / "eval_masks" / (n + ".png")), cv2.IMREAD_GRAYSCALE)
                cols.append(skyline_columns(lab, np.load(rdir / "median" / (n + ".npy")), R, cam))
        has, Ht, Yt = azimuth_table(cols, up, e1, e2)
        az_cover.append(float(has.mean()))
        for n in faces:
            R, C, cam = V[n]
            lab = cv2.imread(str(vdir / "eval_masks" / (n + ".png")), cv2.IMREAD_GRAYSCALE)
            sky_px += int((lab == 85).sum())
            ids = np.load(rdir / "splat_id" / (n + ".npy"))
            W = np.load(rdir / "splat_w" / (n + ".npy")).astype(np.float64)
            W_all += W.sum()
            v = mu[ids] - C
            W_inv += float((W / np.maximum(np.linalg.norm(v, axis=1), 1e-12)).sum())
            y = v @ up
            h = np.linalg.norm(v - y[:, None] * up, axis=1)
            b = azimuth_bin(v, up, e1, e2)
            line = has[b]
            W_noline += W[~line].sum()
            H, Y = Ht[b], Yt[b]
            edge = line & (y * H <= Y * h)
            W_edge += W[edge].sum()
            nearer = line & ~edge & (h < H)
            ds = np.full(len(ids), np.inf)
            with np.errstate(divide="ignore", invalid="ignore"):
                ds[nearer] = ((H * y - h * Y)[nearer] / (H - h)[nearer]) / hc
            ds[edge] = np.nan
            curve += np.array([W[ds <= g].sum() for g in GRID])
            np.savez_compressed(odir / (n.replace("/", "__") + ".npz"), ids=ids, W=W.astype(np.float32),
                                dstar=ds.astype(np.float32))
            fin = np.isfinite(ds)
            med = np.inf
            if fin.any():
                o = np.argsort(ds[fin])
                cw = np.cumsum(W[fin][o])
                med = float(ds[fin][o][np.searchsorted(cw, cw[-1] / 2)])
            tot = max(W.sum(), 1e-12)
            per_face[n] = {"W": float(W.sum()), "K": int(len(ids)), "dstar_wmedian_finite_hc": med,
                           "share_finite": float(W[fin].sum() / tot),
                           "share_behind_subject": float(W[line & ~edge & ~nearer].sum() / tot),
                           "share_edge": float(W[edge].sum() / tot), "share_no_skyline": float(W[~line].sum() / tot)}
    occ = curve / max(sky_px, 1)
    T9 = [0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0]
    return {"render": str(rdir), "cam_height": hc, "sky_px": sky_px, "sky_cover": W_all / max(sky_px, 1), "ospc_sky": hc * W_inv / max(sky_px, 1),
            "no_skyline_cover": W_noline / max(sky_px, 1), "edge_cover": W_edge / max(sky_px, 1),
            "azimuth_with_skyline": az_cover,
            "occ_at": {f"D{d}": float(np.interp(d, GRID, occ)) for d in REPORT},
            "occ_area_T9": float(np.mean([np.interp(t, GRID, occ) for t in T9])),
            "occ_max": float(occ[-1]), "curve": {"delta_hc": GRID.tolist(), "occ": occ.tolist()},
            "faces": per_face}


def masks(vdir: Path, out: Path):
    n = px = 0
    for p in (vdir / "eval_masks").rglob("*.png"):
        m = ((cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) == 85) * 255).astype(np.uint8)
        o = out / p.relative_to(vdir / "eval_masks")
        o.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(o), m)
        n, px = n + 1, px + int((m > 0).sum())
    print(json.dumps({"faces": n, "sky_px": px, "out": str(out)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("masks")
    m.add_argument("views"); m.add_argument("out")
    s = sp.add_parser("score")
    s.add_argument("views"); s.add_argument("render"); s.add_argument("model"); s.add_argument("ref"); s.add_argument("out")
    s.add_argument("--maps", help="folder for the per-face Delta* files (default: beside <out.json>)")
    a = ap.parse_args()
    if a.cmd == "masks":
        masks(Path(a.views), Path(a.out))
    else:
        o = Path(a.out)
        res = run(Path(a.views), Path(a.render), Path(a.model), Path(a.ref), Path(a.maps) if a.maps else o.with_suffix(""))
        o.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k not in ("curve", "faces")}, indent=1))
