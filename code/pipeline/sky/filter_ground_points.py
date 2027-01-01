"""Drop SfM points that lie under the ground the cameras walked on, so training does not start big splats there.

A camera walking a path sees the floor at grazing angles, and triangulation error at grazing angles runs along the
line of sight: behind the floor, i.e. under it. Those points are few (0015: 0.7 %) and isolated, so training starts
each as a splat as wide as its neighbour distance; they become the blobs seen from under the floor


  python filter_ground_points.py <model dir> -o <out model dir> [--depth 0.15] [--reach 0] [--segment 10]
                                 [--max-drop 2] [--preview side.png] [--dry-run]

<model dir> holds cameras.bin, images.bin, points3D.bin (e.g. sparse/sb_sky/0). Writes the same three files
without the cut points (images.bin still lists their ids in its tracks, as filter_sky_points.py), the numbers as
ground.json and per point heights for a review slider as ground_points.npz (both in --report-dir, default -o).

The rule is SplatDesk F8's (GSTool src/core/clean.py ground(), m_f8(), auto_depth()) on points instead of splats:
  up      the normal of the floor plane under the cameras (RANSAC within 25 degrees of the mean camera up),
          not the camera up itself (0015: 7.2 degrees apart, and the path's side slope came out as under the floor)
  drop    the densest layer below the nearest camera, among points within 0.1 R of it across up
  ground  per station (distinct camera centre): the median height of the points within 0.06 R across up whose
          nearest station it is, 0.5..2 drops below it, pooled over the `segment` stations on either side; 30 at least
  H       camera height: the median of station - ground
  surface between stations: their grounds weighted by 1 / distance^2 over the 8 nearest
  cut     deeper than `depth` H under the surface (0 = automatic: past the floor peak where the count first falls
          under 5 % of it), within `reach` H of the path across up (0 = anywhere)
The depth differs from F8's on purpose: points of a floor sit within ~0.1 H of it, a trained
floor layer reaches ~0.35 H under it, so points cut at 0.15 H and splats at 0.5 H or deeper.

Exit 0: written (or nothing under the ground: written unchanged). Exit 3: more than --max-drop % would go; nothing is
written. Exit 4: no floor under the cameras; nothing is written. --dry-run writes only --preview.
"""
import argparse
import json
import math
import os
import shutil
import struct
import sys

import numpy as np

GROUND_R = 0.06   # a station's ground: the points within this (R) of it across up
GROUND_K = 8      # the surface between stations: this many nearest
AUTO_FALL = 0.05  # automatic depth: where the count under the floor peak first falls under this share of it
AUTO_BIN = 0.02   # ... counted per this (H)
AUTO_MIN = 0.1    # ... and never shallower (H): a floor's points sit within ~0.1 H of it (0015
                  # falls under 5 % at 0.06 H, inside that band). F8 keeps 0.5 H for splats


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_cameras(path):
    """(centres (M,3), ups (M,3)): camera -y in the world."""
    b = open(path, 'rb').read()
    n, = struct.unpack('<Q', b[:8]); o = 8; C, U = [], []
    for _ in range(n):
        q = struct.unpack('<4d', b[o + 4:o + 36]); t = np.array(struct.unpack('<3d', b[o + 36:o + 60])); o += 64
        o = b.index(b'\0', o) + 1
        npts, = struct.unpack('<Q', b[o:o + 8]); o += 8 + npts * 24
        R = qrot(q)
        C.append(-R.T @ t); U.append(R.T @ np.array([0.0, -1.0, 0.0]))
    return np.array(C), np.array(U)


def read_points(path):
    """(raw record bytes per point, xyz (N,3), rgb (N,3) uint8)."""
    b = open(path, 'rb').read()
    n, = struct.unpack('<Q', b[:8]); o = 8; raws, xyz, rgb = [], [], []
    for _ in range(n):
        start = o
        xyz.append(struct.unpack('<3d', b[o + 8:o + 32])); rgb.append(b[o + 32:o + 35])
        o += 8 + 24 + 3 + 8
        tl, = struct.unpack('<Q', b[o:o + 8]); o += 8 + tl * 8
        raws.append(b[start:o])
    return raws, np.array(xyz, dtype=np.float64).reshape(-1, 3), np.frombuffer(b''.join(rgb), np.uint8).reshape(-1, 3)


def across(up):
    """Two unit axes across `up` (columns), as F8's _across."""
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(up, e1)], 1)


def flat(P, up):
    return P - np.outer(P @ up, up)


def nearest(Q, P, k=1, chunk=4096):
    """(distances, indices), each (len(Q), k) nearest first: the k points of P nearest each of Q. Brute force in
    chunks (P is the cameras, a few thousand at most), so the tool needs numpy only (no scipy in the tool Python)."""
    k = min(k, len(P))
    P2 = (P * P).sum(1)
    D, J = np.empty((len(Q), k)), np.empty((len(Q), k), np.int64)
    for a in range(0, len(Q), chunk):
        q = Q[a:a + chunk]
        d2 = np.maximum((q * q).sum(1)[:, None] - 2 * q @ P.T + P2[None], 0)
        j = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(P) else np.tile(np.arange(len(P)), (len(q), 1))
        dj = np.take_along_axis(d2, j, 1)
        o = np.argsort(dj, axis=1)
        J[a:a + chunk], D[a:a + chunk] = np.take_along_axis(j, o, 1), np.sqrt(np.take_along_axis(dj, o, 1))
    return D, J


def nearest_within(Q, P, r):
    """(distance, index) of the nearest of P for each of Q; distance inf where farther than r."""
    d, j = nearest(Q, P)
    d, j = d[:, 0], j[:, 0]
    return np.where(d < r, d, np.inf), j


def drop_under(X, cams, up, R, bins=400):
    """The densest layer below the nearest camera (positive), among points within 0.1 R of it across up; None
    without one (SplatDesk f4_cap's drop, counting points instead of opacity)."""
    d, j = nearest_within(flat(X, up), flat(cams, up), 0.1 * R)
    near = d < np.inf
    h = (X[near] - cams[j[near]]) @ up
    lo, hi = -1.0 * R, -0.02 * R
    h = h[(h > lo) & (h < hi)]
    if len(h) < 100:
        return None
    n, edges = np.histogram(h, bins=bins, range=(lo, hi))
    k = int(np.argmax(n))
    return -float((edges[k] + edges[k + 1]) / 2)


def floor_plane(X, up, cams, R, drop, max_tilt=25.0, iters=400):
    """Normal (along `up`) of the largest plane among the points just under the cameras (RANSAC, then a
    least-squares fit to its inliers); None without one. SplatDesk align.floor_plane on the band 0.5..2 drops
    under the nearest camera, within 0.3 R of the path."""
    d, j = nearest_within(flat(X, up), flat(cams, up), 0.3 * R)
    near = d < np.inf
    h = (X[near] - cams[j[near]]) @ up
    P = X[near][(h < -0.5 * drop) & (h > -2 * drop)]
    if len(P) < 500:
        return None
    rng = np.random.default_rng(0)
    if len(P) > 200_000:
        P = P[rng.choice(len(P), 200_000, replace=False)]
    tol = 0.004 * R
    cos_max = math.cos(math.radians(max_tilt))
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        if abs(n @ up) < cos_max:
            continue
        k = int((np.abs((P - a) @ n) < tol).sum())
        if k > best_n:
            best, best_n = (n, a), k
    if best is None:
        return None
    n, a = best
    inl = P[np.abs((P - a) @ n) < tol]
    n = np.linalg.svd(inl - inl.mean(0), full_matrices=False)[2][2]
    n = n if n @ up > 0 else -n
    return n / np.linalg.norm(n)


def auto_depth(depth):
    """Going down from the floor peak (counts per AUTO_BIN H between 1 H above and 5 H under), the first depth
    whose count is under AUTO_FALL of the peak, AUTO_MIN at least; 0.15 H if unclear. F8's rule with its own floor."""
    n, edges = np.histogram(depth, bins=int(6 / AUTO_BIN), range=(-1.0, 5.0))
    if n.max() < 100:
        return 0.15
    p = int(np.argmax(n))
    a = max(p, int(np.searchsorted(edges, AUTO_MIN - 1e-9)))
    low = np.nonzero(n[a:] < AUTO_FALL * n[p])[0]
    return float(f"{edges[a + low[0]]:.2g}") if len(low) else 0.15


def measure(X, C, U, segment=10):
    """{up, R, drop, H, depth (per point, H under the surface), path (per point, H across up to the nearest
    station with a ground), stations, grounds, tilt} or {"error": ...}."""
    cam_up = U.mean(0); cam_up /= np.linalg.norm(cam_up)
    centre = np.median(C, axis=0)
    R = float(np.median(np.linalg.norm(flat(C - centre, cam_up), axis=1))) or 1.0
    _, first = np.unique(np.round(C / (1e-6 * R)).astype(np.int64), axis=0, return_index=True)
    st = C[np.sort(first)]                                  # stations: a 360 rig's lenses share one centre
    drop = drop_under(X, st, cam_up, R)
    if drop is None:
        return {"error": "카메라 아래 바닥층이 없음"}
    up = floor_plane(X, cam_up, st, R, drop)
    if up is None:
        return {"error": "카메라 아래 바닥 평면이 없음"}
    tilt = math.degrees(math.acos(float(np.clip(up @ cam_up, -1, 1))))
    drop = drop_under(X, st, up, R) or drop                 # again, across the floor's up
    B = across(up)
    hs = st @ up
    d, j = nearest_within(X @ B, st @ B, GROUND_R * R)
    near = d < np.inf
    j = j[near]
    h = X[near] @ up - hs[j]
    keep = (h < -0.5 * drop) & (h > -2 * drop)
    j, h = j[keep], h[keep]
    order = np.argsort(j, kind="stable")
    j, h = j[order], h[order]
    bounds = np.searchsorted(j, np.arange(len(st) + 1))
    k = min(2 * max(int(segment), 0) + 1, len(st))
    nb = nearest(st, st, k)[1]
    g = np.full(len(st), np.nan)
    for i in range(len(st)):
        pool = np.concatenate([h[bounds[n]:bounds[n + 1]] for n in nb[i]])
        if len(pool) >= 30:
            g[i] = hs[i] + float(np.median(pool))
    ok = np.isfinite(g)
    if not ok.any():
        return {"error": "카메라마다 잰 바닥이 없음"}
    H = float(np.median(hs[ok] - g[ok]))
    dd, jj = nearest(X @ B, (st @ B)[ok], GROUND_K)
    w = 1.0 / np.maximum(dd, 1e-6 * R) ** 2
    depth = ((w * g[ok][jj]).sum(1) / w.sum(1) - X @ up) / H
    return {"up": up, "cam_up": cam_up, "tilt": tilt, "R": R, "drop": drop, "H": H, "depth": depth,
            "path": dd[:, 0] / H, "stations": st, "grounds": g, "ok": ok, "B": B}


def write_model(model, out, raws, cut):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'points3D.bin'), 'wb') as f:
        f.write(struct.pack('<Q', int((~cut).sum())))
        for raw, c in zip(raws, cut):
            if not c:
                f.write(raw)
    for fn in ('cameras.bin', 'images.bin'):
        shutil.copy2(os.path.join(model, fn), os.path.join(out, fn))


def write_ply(path, X, rgb):
    v = np.empty(len(X), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    v['x'], v['y'], v['z'] = X.T.astype(np.float32)
    v['red'], v['green'], v['blue'] = rgb.T
    with open(path, 'wb') as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        f.write(v.tobytes())


def plan_coords(X, m):
    """(s, t) per point and (sc, tc) per station: the floor plane's axes, s along the walk (its main direction)."""
    P = X @ m["B"]; st = m["stations"] @ m["B"]
    mc = st.mean(0); ax = np.linalg.svd(st - mc, full_matrices=False)[2]
    return (P - mc) @ ax[0], (P - mc) @ ax[1], (st - mc) @ ax[0], (st - mc) @ ax[1]


def save_points(path, X, m, auto, ids=None, rgb=None):
    """What the review slider redraws from without measuring again (in the review): per point
    s, t (top view), height above the ground and distance to the path (H); the stations; H, R, tilt, auto depth.
    ids, rgb: the point3D ids and colours, for the batch tool's hand edit (design note)."""
    s, t, sc, tc = plan_coords(X, m)
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'wb') as f:
        np.savez(f, s=f32(s), t=f32(t), height=f32(-m["depth"]), path=f32(m["path"]), sc=f32(sc), tc=f32(tc),
                 H=m["H"], R=m["R"], tilt=m["tilt"], auto=auto,
                 **({} if ids is None else {"ids": np.asarray(ids, np.int64)}),
                 **({} if rgb is None else {"rgb": np.asarray(rgb, np.uint8)}))


def preview(path, X, m, cut, depth_cut, W=1600):
    """Side view along the path (height above the ground surface in H, -4.5..3) over a top view; kept grey, cut
    red."""
    import cv2
    PAD = 50
    bg, grey, red, cam, txt = (24, 22, 20), (150, 150, 150), (60, 60, 255), (255, 200, 80), (230, 230, 230)
    hg = -m["depth"]
    s, t, sc, tc = plan_coords(X, m)
    xr = (np.percentile(s, 0.2) - 0.02 * np.ptp(s), np.percentile(s, 99.8) + 0.02 * np.ptp(s))

    def panel(yr, hpx):
        img = np.full((hpx, W, 3), bg, np.uint8)
        px = lambda a: np.clip((PAD + (a - xr[0]) / (xr[1] - xr[0]) * (W - 2 * PAD)).astype(int), 0, W - 1)  # noqa: E731
        py = lambda b: np.clip((hpx - PAD - (b - yr[0]) / (yr[1] - yr[0]) * (hpx - 2 * PAD)).astype(int), 0, hpx - 1)  # noqa: E731
        return img, px, py

    img1, px, py = panel((-4.5, 3.0), 560)
    for yv, col, lab in ((0, (120, 200, 120), "ground"), (-depth_cut, red, f"cut below -{depth_cut:g} H"),
                         (1, cam, "cameras (1 H)")):
        yy = int(py(np.array(yv)))
        cv2.line(img1, (PAD, yy), (W - PAD, yy), col, 1, cv2.LINE_AA)
        cv2.putText(img1, lab, (W - PAD - 220, yy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    k = ~cut & (hg > -4.5) & (hg < 3)
    img1[py(hg[k]), px(s[k])] = grey
    for a, b in zip(px(s[cut]), py(np.clip(hg[cut], -4.4, 3))):
        cv2.circle(img1, (int(a), int(b)), 3, red, -1, cv2.LINE_AA)
    cv2.putText(img1, f"side: height above the ground (H = {m['H']:.4g}); red = cut {int(cut.sum()):,} of {len(X):,} "
                f"({cut.mean():.2%}); deeper than 4.5 H drawn at the bottom", (PAD, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                txt, 1, cv2.LINE_AA)
    tr = (np.percentile(t, 0.2) - 0.02 * np.ptp(t), np.percentile(t, 99.8) + 0.02 * np.ptp(t))
    hp = int(min(900, max(240, (W - 2 * PAD) * (tr[1] - tr[0]) / (xr[1] - xr[0]) + 2 * PAD)))
    img2, px2, py2 = panel(tr, hp)
    img2[py2(t[~cut]), px2(s[~cut])] = grey
    for a, b in zip(px2(sc), py2(tc)):
        cv2.circle(img2, (int(a), int(b)), 2, cam, -1)
    for a, b in zip(px2(s[cut]), py2(t[cut])):
        cv2.circle(img2, (int(a), int(b)), 3, red, -1, cv2.LINE_AA)
    cv2.putText(img2, "top: grey = kept, red = cut, yellow = cameras", (PAD, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt, 1,
                cv2.LINE_AA)
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or '.png', np.vstack([img1, img2]))
    if ok:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        buf.tofile(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model', help='folder with cameras.bin, images.bin, points3D.bin')
    ap.add_argument('-o', '--out', help='output model folder (not with --dry-run)')
    ap.add_argument('--depth', type=float, default=0.15, help='cut deeper than this (H) under the ground; 0 = automatic. default 0.15')
    ap.add_argument('--reach', type=float, default=0.0, help='only within this (H) of the path across up; 0 = anywhere (default)')
    ap.add_argument('--segment', type=int, default=10, help='stations on either side pooled for one ground. default 10')
    ap.add_argument('--max-drop', type=float, default=2.0, help='stop (exit 3) if more than this %% would go. default 2')
    ap.add_argument('--preview', help='write the side and top view picture here')
    ap.add_argument('--report-dir', help='where ground.json and ground_points.npz go (default: -o)')
    ap.add_argument('--dry-run', action='store_true', help='measure and count only')
    a = ap.parse_args()
    if not a.dry_run and not a.out:
        ap.error('-o is needed (or --dry-run)')
    rep = a.report_dir or a.out
    C, U = read_cameras(os.path.join(a.model, 'images.bin'))
    raws, X, rgb = read_points(os.path.join(a.model, 'points3D.bin'))
    print(f'points: {len(X):,}, cameras: {len(C)}', flush=True)
    m = measure(X, C, U, a.segment)
    info = {"points": len(X), "depth": a.depth, "reach": a.reach, "segment": a.segment, "max_drop": a.max_drop}
    def save_info():
        if rep:
            os.makedirs(rep, exist_ok=True)
            with open(os.path.join(rep, 'ground.json'), 'w', encoding='utf-8') as f:
                json.dump(info, f, ensure_ascii=False, indent=1)

    if "error" in m:
        print(f'no floor: {m["error"]}', flush=True)
        info["error"] = m["error"]
        save_info()
        sys.exit(4)
    near = m["path"] < 0.06 * m["R"] / m["H"]
    auto = auto_depth(m["depth"][near])
    depth = a.depth if a.depth > 0 else auto
    cut = m["depth"] > depth
    if a.reach > 0:
        cut &= m["path"] < a.reach
    share = float(cut.mean()) if len(cut) else 0.0
    info.update({"H": round(m["H"], 6), "R": round(m["R"], 6), "drop": round(m["drop"], 6), "up": m["up"].round(6).tolist(),
                 "tilt": round(m["tilt"], 2), "stations": len(m["stations"]), "grounds": int(m["ok"].sum()),
                 "auto_depth": auto, "depth_used": depth, "cut": int(cut.sum()), "share": round(share, 5),
                 "deep_1h": int((m["depth"] > 1).sum())})
    print(f'up = floor plane, {m["tilt"]:.1f} deg from the camera up; H = {m["H"]:.4g} (R {m["R"]:.4g}); '
          f'ground at {int(m["ok"].sum())} of {len(m["stations"])} stations', flush=True)
    print(f'depth {depth:g} H{" (auto)" if a.depth <= 0 else ""} (auto would be {auto:g}), reach '
          f'{"anywhere" if a.reach <= 0 else f"{a.reach:g} H"}: cut {int(cut.sum()):,} ({share:.2%})', flush=True)
    if a.preview:
        preview(a.preview, X, m, cut, depth)
    if rep:
        save_points(os.path.join(rep, 'ground_points.npz'), X, m, auto,
                    ids=[struct.unpack('<Q', r[:8])[0] for r in raws], rgb=rgb)
    if a.dry_run:
        return
    if share * 100 > a.max_drop:
        info["stopped"] = f"{share:.2%} > {a.max_drop:g} %"
        save_info()
        print(f'stopped: {share:.2%} would go, over --max-drop {a.max_drop:g} %; nothing written', flush=True)
        sys.exit(3)
    write_model(a.model, a.out, raws, cut)
    save_info()
    print(f'points: {len(X):,} -> {int((~cut).sum()):,} kept ({int(cut.sum()):,} under the ground dropped) -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
