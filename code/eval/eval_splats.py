r"""model-side numbers of a trained splat PLY (plan section 5): splat count, file size, and the sky
splat share -- splats whose centre falls in the sky mask of more than --share of the training views that see it,
the projection of plan 3.5 (no occlusion test):

  rho  = median over every 10th frame of [median_k |X_k - C_i|]     (X_k: the SfM points)
  V(p) = { training frame i : |p - C_i| < rho, p inside frame i }
  s(p) = |{ i in V(p) : sky_i(pi_i(p)) }| / |V(p)|      sky splat: s(p) > --share (0.5)

usage: python -I eval_splats.py <run or job folder> <splat.ply> [--holdout views/holdout.txt] [--sky <mask folder>]
       [--share 0.5] [--json out.json]
The test views (--holdout) are left out of V(p). Bytes = sky splats x the PLY's bytes per splat.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository: pipeline.sb
from pipeline.sb.seedpts import _project, read_cameras, read_frames  # noqa: E402
from pipeline.sb import pointedit as pe  # noqa: E402
from eval.run_paths import run_paths  # noqa: E402

PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4", "uint": "u4",
             "short": "i2", "ushort": "u2", "int32": "i4", "uint32": "u4"}


def ply_xyz(path: Path) -> tuple[np.ndarray, int]:
    """(N,3) float64 centres and bytes per splat of a binary little-endian PLY."""
    with open(path, "rb") as f:
        head, props, n = b"", [], 0
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        for ln in head.decode("ascii", "replace").splitlines():
            p = ln.split()
            if p[:2] == ["element", "vertex"]:
                n = int(p[2])
            elif p[:1] == ["property"] and n:
                props.append((p[2], "<" + PLY_TYPES[p[1]]))
        assert "binary_little_endian" in head.decode("ascii", "replace"), "binary little-endian PLY only"
        v = np.fromfile(f, dtype=np.dtype(props), count=n)
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64), np.dtype(props).itemsize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("ply")
    ap.add_argument("--holdout")
    ap.add_argument("--sky")
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--json")
    ap.add_argument("--save", help="npz with centres, sky flag, cameras (for figure F2)")
    a = ap.parse_args()
    t0 = time.time()
    job, ply = Path(a.job), Path(a.ply)
    rp = run_paths(job)
    view = rp["view"]
    sp = view / "sparse" / "0"
    sky_dir = Path(a.sky) if a.sky else view / "sky_masks"
    cams = read_cameras(sp / "cameras.bin")
    frames = read_frames(sp / "images.bin")
    test = set()
    if not a.holdout and rp["holdout"]:
        a.holdout = str(rp["holdout"])
    if a.holdout:
        test = {ln.split("#")[0].strip().replace("\\", "/") for ln in
                Path(a.holdout).read_text(encoding="utf-8").splitlines() if ln.split("#")[0].strip()}
    frames = [f for f in frames if f[0] not in test]
    C = np.array([-R.T @ t for _, R, t, _, _ in frames])
    _, X, _, _ = pe.read_points(rp["sfm"] / "points3D.bin")
    rho = float(np.median([np.median(np.linalg.norm(X - c, axis=1)) for c in C[::10]]))
    P, stride = ply_xyz(ply)
    n = len(P)
    sky_n = np.zeros(n, np.int32)
    seen = np.zeros(n, np.int32)
    for i, ((name, R, t, _, cid), c) in enumerate(zip(frames, C)):
        sk = cv2.imread(str(sky_dir / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        if sk is None:
            continue
        near = np.nonzero(((P - c) ** 2).sum(1) < rho * rho)[0]
        if not len(near):
            continue
        h, w = sk.shape
        vv, u, _, ok = _project(P[near], c, R, cams[cid], h, w)
        near, vv, u = near[ok], vv[ok], u[ok]
        seen[near] += 1
        sky_n[near] += sk[vv, u] > 127
        print(f"\r{i + 1}/{len(frames)} frames", end="", flush=True)
    print()
    s = np.where(seen > 0, sky_n / np.maximum(seen, 1), 0)
    sky = s > a.share
    res = {"ply": str(ply), "splats": n, "bytes": ply.stat().st_size, "bytes_per_splat": stride,
           "training_frames": len(frames), "test_left_out": len(test), "rho": rho, "share_cut": a.share,
           "sky_masks": str(sky_dir), "seen": int((seen > 0).sum()), "sky_splats": int(sky.sum()),
           "sky_fraction": float(sky.sum() / n), "sky_bytes": int(sky.sum()) * stride,
           "unseen_splats": int((seen == 0).sum()), "sec": round(time.time() - t0, 1)}
    print(json.dumps(res, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.save:      # for figures (F2): splat centres, the sky flag, cameras and their up vectors
        up = np.array([R.T @ np.array([0.0, -1.0, 0.0]) for _, R, _, _, _ in frames])
        np.savez_compressed(a.save, P=P.astype(np.float32), sky=sky, seen=seen > 0, C=C.astype(np.float32),
                            up=up.astype(np.float32), rho=rho)


if __name__ == "__main__":
    main()
