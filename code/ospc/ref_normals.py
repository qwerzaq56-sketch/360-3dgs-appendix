r"""Reference surface: points (build_reference.py) + the training frames' normals (MoGe-2).

  python ref_normals.py <points dir (seed.ply + stats.json)> <train_dataset> <hc.npz> <out.npz>
<hc.npz>: eval/eval_shell.py ref output; only its cam_height (h_c) is read.
Positions: the points as they are (rows after stats["sfm"]; 0 for build_reference.py), one per voxel.
Normals: per point, the normal map value of ONE training frame as inferred (turned toward that camera, not
averaged): the frame that sees the point closest to its lens axis, among the frames where it is in the image,
not masked, and not hidden (within 5 % of the nearest depth point on a coarse z-buffer of that frame).
Writes the eval_shell ref format: q, n, res (1: every point counts as confident), cnt (frames
that see it), cams, voxel (the seed's), cam_height (from <hc.npz>, so every OSPC part uses one h_c).
The reference is only "points + normals": another source (e.g. LiDAR) can replace it in the same format.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository: pipeline.sb
from pipeline.sb import seedpts as sd  # noqa: E402

ZB = 4          # z-buffer cell = ZB x ZB pixels of the depth map
VIS_TOL = 0.05
MAX_DEG = 80.0


def read_xyz(p: Path):
    raw = p.read_bytes()
    h = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:h].decode().splitlines()
    n = int(next(l for l in head if l.startswith("element vertex")).split()[-1])
    props = [l.split()[1:] for l in head if l.startswith("property")]
    dt = np.dtype([(nm, {"float": "<f4", "uchar": "u1", "double": "<f8"}[t]) for t, nm in props])
    a = np.frombuffer(raw[h:], dt, count=n)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)


def main(seed: Path, view: Path, old: Path, out: Path):
    st = json.loads((seed / "stats.json").read_text(encoding="utf-8"))
    P = read_xyz(seed / "seed.ply")[int(st["sfm"]):]
    sp = view / "sparse" / "0"
    cams = sd.read_cameras(sp / "cameras.bin")
    frames = sd.read_frames(sp / "images.bin")
    best_ang = np.full(len(P), np.inf)
    N = np.zeros((len(P), 3))
    cnt = np.zeros(len(P), np.int32)
    Cs = []
    for name, R, t, _, cid in frames:
        cam = cams[cid]
        C = -R.T @ t
        Cs.append(C)
        stem = Path(name).with_suffix(".png")
        nim = sd.imread(view / "normals" / stem, cv2.IMREAD_COLOR)
        msk = sd.imread(view / "masks" / (name + ".png"), cv2.IMREAD_GRAYSCALE)
        h, w = nim.shape[:2]
        vv, uu, r, ok = sd._project(P, C, R, cam, h, w)
        if msk is not None:
            ok &= sd._at(msk, vv, uu, h, w) > 127
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        cell = (vv[idx] // ZB) * (w // ZB + 1) + uu[idx] // ZB
        zb = np.full(cell.max() + 1, np.inf)
        np.minimum.at(zb, cell, r[idx])
        idx = idx[r[idx] <= zb[cell] * (1 + VIS_TOL)]
        dirs, _ = sd.rays(cam, vv[idx], uu[idx], h, w)
        ang = np.degrees(np.arccos(np.clip(dirs[:, 2], -1, 1)))
        keep = ang < MAX_DEG
        idx, ang = idx[keep], ang[keep]
        cnt[idx] += 1
        nv = sd._at(nim, vv[idx], uu[idx], h, w)[:, ::-1].astype(np.float64) / 127.5 - 1
        nl = np.linalg.norm(nv, axis=1)
        good = (nl > 0.5) & (ang < best_ang[idx])
        idx, nv, nl = idx[good], nv[good], nl[good]
        n = (nv / nl[:, None]) @ R
        n *= np.where(np.einsum("ij,ij->i", n, C - P[idx]) < 0, -1, 1)[:, None]
        N[idx] = n
        best_ang[idx] = ang[good]
    has = np.isfinite(best_ang)
    o = np.load(old)
    np.savez_compressed(out, q=P[has].astype(np.float32), n=N[has].astype(np.float32),
                        res=np.ones(int(has.sum()), np.float32), cnt=cnt[has], cams=np.array(Cs, np.float32),
                        voxel=float(st["voxel"]), cam_height=float(o["cam_height"]),
                        source=str(seed), normals_from=str(view / "normals"))
    print(json.dumps({"depth_points": len(P), "with_normal": int(has.sum()), "frames": len(frames),
                      "best_angle_deg_p50_p90": np.percentile(best_ang[has], [50, 90]).round(1).tolist(),
                      "frames_seeing_p50": float(np.median(cnt[has])), "voxel": st["voxel"],
                      "cam_height": float(o["cam_height"]), "out": str(out)}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) != 4:
        sys.exit(__doc__)
    main(Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3]))
