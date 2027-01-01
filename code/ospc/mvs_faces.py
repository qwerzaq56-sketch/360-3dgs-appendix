"""A dual-fisheye run as pinhole faces, for MVS (ablation A3) and for the reference surface (OSPC).

COLMAP's image_undistorter keeps only the middle of a ~190 deg fisheye, which loses the floor at the rim. So each fisheye frame becomes 5 pinhole faces (centre, up, down, left, right; tilted
TILT deg, FOV deg wide), the SfM poses and tracks carried over exactly (no new SfM).

usage: python mvs_faces.py <frames> <masks> <sparse/0> <out folder> [--fov 100] [--tilt 60] [--size 1200]
       [--faces 0,2,3,4] [--every 2]   (fewer faces: 0 centre 1 up 2 down 3 left 4 right; every Nth frame)
writes <out>/images/<cam>/<frame>_f<k>.jpg, <out>/masks/<same name>.png (0 = ignore: lens rim, people),
<out>/sparse/{cameras,images,points3D}.txt, <out>/split.json
"""
from __future__ import annotations

import argparse, json, struct, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository: pipeline.sb
from pipeline.sb.seedpts import _fish, _distort, _lens, read_cameras  # noqa: E402

FISHEYE = (5, 10)


def read_images(path: Path):
    """id -> (qvec, tvec, cam_id, name, xys (n,2), p3d ids (n,))"""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, *qt, cid = struct.unpack("<i7di", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            m = struct.unpack("<Q", f.read(8))[0]
            a = np.frombuffer(f.read(24 * m), dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
            out[iid] = (np.array(qt[:4]), np.array(qt[4:]), cid, name.decode(), a["id"].copy())
    return out


def read_points(path: Path):
    """id -> (xyz, rgb, err)"""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid, x, y, z, r, g, b, e = struct.unpack("<Q3d3Bd", f.read(43))
            tl = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * tl)
            out[pid] = (np.array([x, y, z]), (r, g, b), e)
    return out


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rquat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = s / 4
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def faces(tilt_deg):
    """Rows: face right, down, forward in the camera frame (x right, y down, z forward)."""
    a = np.radians(tilt_deg)
    s, c = np.sin(a), np.cos(a)
    out = [np.eye(3)]
    for sg in (-1, 1):      # up, down
        out.append(np.array([[1, 0, 0], [0, c, -sg * s], [0, sg * s, c]]))
    for sg in (-1, 1):      # left, right
        out.append(np.array([[c, 0, -sg * s], [0, 1, 0], [sg * s, 0, c]]))
    return out


def fish_project(xc, cam):
    """Camera-frame points (n,3) -> fisheye pixel coords (u, v; pixel centre at i+0.5) and inside-lens flag."""
    (fx, fy, cx, cy), k = _fish(cam)
    rxy = np.hypot(xc[:, 0], xc[:, 1])
    th = np.arctan2(rxy, xc[:, 2])
    s = th / np.maximum(rxy, 1e-12)
    da, db = _distort(xc[:, 0] * s, xc[:, 1] * s, k)
    return fx * da + cx, fy * db + cy, th < _lens(cam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", help="folder with cam0/ cam1/")
    ap.add_argument("masks", help="masks/ (0 = ignore), <cam>/<frame>.jpg.png")
    ap.add_argument("sparse", help="SfM model, sparse/0 (.bin)")
    ap.add_argument("out")
    ap.add_argument("--fov", type=float, default=100)
    ap.add_argument("--tilt", type=float, default=60)
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--limit", type=int, default=0, help="first N frames only (a quick look)")
    ap.add_argument("--faces", default="0,1,2,3,4", help="which faces: 0 centre, 1 up, 2 down, 3 left, 4 right")
    ap.add_argument("--every", type=int, default=1, help="every Nth frame (the same frames of both cameras)")
    a = ap.parse_args()
    t0 = time.time()
    frames, masks, sp, out = Path(a.frames), Path(a.masks), Path(a.sparse), Path(a.out)
    cams = read_cameras(sp / "cameras.bin")
    imgs = read_images(sp / "images.bin")
    pts = read_points(sp / "points3D.bin")
    if a.every > 1:
        stems = sorted({Path(v[3]).stem for v in imgs.values()})
        keep = set(stems[::a.every])
        imgs = {i: v for i, v in imgs.items() if Path(v[3]).stem in keep}
    if a.limit:
        imgs = {i: imgs[i] for i in sorted(imgs)[:a.limit]}
    use = [int(x) for x in a.faces.split(",")]
    assert cams and all(c[0] in FISHEYE for c in cams.values()), "fisheye cameras only"

    S = a.size
    f = S / 2 / np.tan(np.radians(a.fov / 2))
    c0 = S / 2
    F = faces(a.tilt)
    vv, uu = np.mgrid[0:S, 0:S].astype(np.float64)
    ray = np.stack([(uu.ravel() + 0.5 - c0) / f, (vv.ravel() + 0.5 - c0) / f, np.ones(S * S)], 1)
    maps = {}
    for cid, cam in cams.items():
        for k, Rf in enumerate(F):
            u, v, ok = fish_project(ray @ Rf, cam)          # face -> camera: Rf^T d, as row vectors d @ Rf
            mx = np.where(ok, u - 0.5, -1).reshape(S, S).astype(np.float32)
            my = np.where(ok, v - 0.5, -1).reshape(S, S).astype(np.float32)
            maps[cid, k] = (mx, my, ok.reshape(S, S))

    (out / "sparse").mkdir(parents=True, exist_ok=True)
    tracks: dict[int, list[tuple[int, int]]] = {}
    lines = []
    nid, skipped = 0, []
    for iid in sorted(imgs):
        q, t, cid, name, pid = imgs[iid]
        img = cv2.imread(str(frames / name), cv2.IMREAD_COLOR)
        if img is None:
            skipped.append(name)
            continue
        mp = masks / (name + ".png")
        msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
        R = qrot(q)
        ids = pid[pid >= 0]
        P = np.array([pts[i][0] for i in ids if i in pts]) if len(ids) else np.zeros((0, 3))
        ids = np.array([i for i in ids if i in pts], dtype=np.int64)
        for k, Rf in enumerate(F):
            if k not in use:
                continue
            nid += 1
            mx, my, ok = maps[cid, k]
            fname = f"{Path(name).with_suffix('')}_f{k}.jpg".replace("\\", "/")
            fi = out / "images" / fname
            fi.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(fi), cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            m = ok.astype(np.uint8) * 255
            if msk is not None:
                sx, sy = msk.shape[1] / img.shape[1], msk.shape[0] / img.shape[0]
                mm = cv2.remap(msk, (mx + 0.5) * sx - 0.5, (my + 0.5) * sy - 0.5, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                m &= np.where(mm > 127, 255, 0).astype(np.uint8)
            fm = out / "masks" / (fname + ".png")
            fm.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(fm), m)
            R2, t2 = Rf @ R, Rf @ t
            obs = []
            if len(P):
                x = P @ R2.T + t2
                z = x[:, 2]
                with np.errstate(all="ignore"):
                    u = f * x[:, 0] / z + c0
                    v = f * x[:, 1] / z + c0
                inside = (z > 1e-6) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
                for j in np.nonzero(inside)[0]:
                    if ok[int(v[j]), int(u[j])]:
                        tracks.setdefault(int(ids[j]), []).append((nid, len(obs)))
                        obs.append(f"{u[j]:.3f} {v[j]:.3f} {int(ids[j])}")
            q2 = rquat(R2)
            lines.append(f"{nid} {' '.join(f'{x:.12g}' for x in q2)} {' '.join(f'{x:.12g}' for x in t2)} 1 {fname}")
            lines.append(" ".join(obs))
        print(f"\r{iid}/{len(imgs)}", end="", flush=True)
    print()
    (out / "sparse" / "cameras.txt").write_text(f"1 PINHOLE {S} {S} {f:.6f} {f:.6f} {c0} {c0}\n", encoding="utf-8")
    (out / "sparse" / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "sparse" / "points3D.txt", "w", encoding="utf-8") as fp:
        for i, tr in tracks.items():
            xyz, rgb, e = pts[i]
            fp.write(f"{i} {xyz[0]:.9g} {xyz[1]:.9g} {xyz[2]:.9g} {rgb[0]} {rgb[1]} {rgb[2]} {e:.6g} "
                     + " ".join(f"{a_} {b_}" for a_, b_ in tr) + "\n")
    info = {"source": str(frames), "frames": len(imgs) - len(skipped), "skipped": skipped, "faces": nid,
            "fov_deg": a.fov, "tilt_deg": a.tilt, "use_faces": use, "every": a.every, "size": S, "focal": f, "points3D": len(tracks),
            "sec": round(time.time() - t0, 1)}
    (out / "split.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
