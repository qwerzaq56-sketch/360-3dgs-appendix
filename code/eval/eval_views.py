r"""The test views of a fisheye run as cube faces (90 deg pinhole), the ground truth and region masks to score
renders against.

usage: python -I eval_views.py <run or job folder> <out folder> [--holdout list.txt] [--every 8] [--offset 0]
       [--size 1024] [--sky <sky mask folder, white = sky>] [--floor-deg 20] [--min-cover 0.02]

Test views: the images of --holdout (default: the run's --holdout list when there is one; one image path per
line as in the SfM model, cam0/00155.jpg, # comments), else every Nth frame, both lenses of the same moment (the
frame stems sorted; --offset picks the phase). Poses from the SfM model, which keeps the test views (run_paths.py).
Cube: oriented by the world up (the run's sky panorama up, else the cameras' mean up: floorcheck.world_up) and the
lens' forward laid flat, so 'down' is always the ground; faces the lens barely sees (< --min-cover) are left out.

writes
  <out>/holdout.txt                     the test images (give it to the training's holdout option)
  <out>/images/<cam>/<stem>_<face>.png  ground truth, the photo remapped (lossless)
  <out>/eval_masks/<same>.png           regions: 0 ignore (lens rim, people), 85 sky, 170 floor, 255 rest
  <out>/sparse/0/{cameras,images,points3D}.txt   PINHOLE cameras for `spirula render --data <out>`
  <out>/views.json                      settings, up, and per face: view, face, pixel counts
regions (plan 5): keep = in the lens and the training mask; sky = keep & sky mask; floor = keep & not sky & ray more
than --floor-deg under the world horizon; rest = keep & not sky & not floor.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository: pipeline.sb
from pipeline.sb.seedpts import _fish, _distort, _lens, read_cameras, read_frames  # noqa: E402
from pipeline.sb import pointedit as pe  # noqa: E402
from eval.run_paths import run_paths  # noqa: E402

FISHEYE = (5, 10)
FACES = ("front", "right", "back", "left", "up", "down")
LABEL = {"ignore": 0, "sky": 85, "floor": 170, "rest": 255}

def world_up(images_bin: Path, pano_json: Path | None = None) -> np.ndarray:
    """The panorama's up when there is one (sky_pano.json), else the cameras' mean up."""
    if pano_json and pano_json.is_file():
        up = np.array(json.loads(pano_json.read_text(encoding="utf-8"))["up"], float)
    else:
        from pipeline.stages import pano_basis
        up = np.array(pano_basis(images_bin)["up"], float)
    return up / np.linalg.norm(up)



def fish_project(xc, cam):
    """Camera-frame directions (n,3) -> fisheye pixel (u, v; pixel centre at i+0.5) and inside-lens flag."""
    (fx, fy, cx, cy), k = _fish(cam)
    rxy = np.hypot(xc[:, 0], xc[:, 1])
    th = np.arctan2(rxy, xc[:, 2])
    s = th / np.maximum(rxy, 1e-12)
    da, db = _distort(xc[:, 0] * s, xc[:, 1] * s, k)
    return fx * da + cx, fy * db + cy, th < _lens(cam)


def rquat(R):
    """3x3 rotation -> COLMAP quaternion (w, x, y, z)."""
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


def cube(forward_world, up):
    """name -> 3x3 rows (right, down, forward) in world coordinates, the cube turned to the lens' level forward."""
    h = forward_world - (forward_world @ up) * up
    if np.linalg.norm(h) < 1e-6:                      # lens straight up or down: any level direction
        h = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    h /= np.linalg.norm(h)
    r = np.cross(-up, h)                              # right = down x forward (x = y x z)
    out = {}
    for name, fwd, down in (("front", h, -up), ("right", r, -up), ("back", -h, -up), ("left", -r, -up),
                            ("up", up, h), ("down", -up, -h)):
        out[name] = np.stack([np.cross(down, fwd), down, fwd])
    return out


def test_images(names: list[str], every: int, offset: int) -> list[str]:
    stems = sorted({Path(n).stem for n in names})
    pick = set(stems[offset::every])
    return sorted(n for n in names if Path(n).stem in pick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    ap.add_argument("--holdout")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--sky", help="sky mask folder (white = sky); default: the training dataset's sky_masks")
    ap.add_argument("--floor-deg", type=float, default=20)
    ap.add_argument("--min-cover", type=float, default=0.02)
    a = ap.parse_args()
    t0 = time.time()
    job, out = Path(a.job), Path(a.out)
    rp = run_paths(job)
    view = rp["view"]
    sp = rp["sfm"]                                    # the SfM model keeps the test views' poses (the training
    cams = read_cameras(sp / "cameras.bin")           # dataset's sparse drops them)
    assert cams and all(c[0] in FISHEYE for c in cams.values()), "fisheye cameras only"
    frames = {f[0]: f for f in read_frames(sp / "images.bin")}
    if not a.holdout and rp["holdout"]:
        a.holdout = str(rp["holdout"])
    if a.holdout:
        test = [ln.split("#")[0].strip().replace("\\", "/") for ln in Path(a.holdout).read_text(encoding="utf-8").splitlines()
                if ln.split("#")[0].strip()]
        miss = [n for n in test if n not in frames]
        if miss:
            raise SystemExit(f"not in the SfM model: {miss[:5]}")
    else:
        test = test_images(list(frames), a.every, a.offset)
    sky_dir = Path(a.sky) if a.sky else view / "sky_masks"
    pano_json = rp["pano_json"]
    up = world_up(sp / "images.bin", pano_json)
    floor_z = np.sin(np.radians(a.floor_deg))

    S = a.size
    f = S / 2 / np.tan(np.radians(45))
    c0 = S / 2
    vv, uu = np.mgrid[0:S, 0:S].astype(np.float64)
    ray = np.stack([(uu.ravel() + 0.5 - c0) / f, (vv.ravel() + 0.5 - c0) / f, np.ones(S * S)], 1)
    unit = ray / np.linalg.norm(ray, axis=1, keepdims=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    lines, rows, nid = [], [], 0
    for n, name in enumerate(test):
        _, R, t, _, cid = frames[name]
        cam = cams[cid]
        C = -R.T @ t
        img = cv2.imread(str(view / "images" / name), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(view / "masks" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        sky = cv2.imread(str(sky_dir / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None or sky is None:
            raise SystemExit(f"missing image, mask or sky mask for {name}")
        for face, Rf in cube(R.T @ np.array([0, 0, 1.0]), up).items():
            d_world = unit @ Rf                                   # face -> world: Rf^T d, as rows d @ Rf
            u, v, ok = fish_project(d_world @ R.T, cam)           # world -> lens: R d
            mx = np.where(ok, u - 0.5, -1).reshape(S, S).astype(np.float32)
            my = np.where(ok, v - 0.5, -1).reshape(S, S).astype(np.float32)
            ok = ok.reshape(S, S)

            def warp(m, sz):
                sx, sy = m.shape[1] / sz[1], m.shape[0] / sz[0]
                return cv2.remap(m, (mx + 0.5) * sx - 0.5, (my + 0.5) * sy - 0.5, cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127

            keep = ok & warp(msk, img.shape)
            if keep.mean() < a.min_cover:
                continue
            is_sky = keep & warp(sky, img.shape)
            is_floor = keep & ~is_sky & ((d_world @ up).reshape(S, S) < -floor_z)
            lab = np.zeros((S, S), np.uint8)
            lab[keep] = LABEL["rest"]
            lab[is_sky] = LABEL["sky"]
            lab[is_floor] = LABEL["floor"]
            stem = f"{Path(name).with_suffix('')}_{face}".replace("\\", "/")
            gt = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            for sub, data in (("images", gt), ("eval_masks", lab)):
                p = out / sub / (stem + ".png")
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), data)
            nid += 1
            R2, t2 = Rf, -Rf @ C
            q = rquat(R2)
            lines += [f"{nid} {' '.join(f'{x:.12g}' for x in q)} {' '.join(f'{x:.12g}' for x in t2)} 1 {stem}.png", ""]
            rows.append({"name": stem, "view": name, "face": face, "keep": int(keep.sum()), "sky": int(is_sky.sum()),
                         "floor": int(is_floor.sum()), "rest": int((keep & ~is_sky & ~is_floor).sum())})
        print(f"\r{n + 1}/{len(test)} views, {nid} faces", end="", flush=True)
    print()
    s0 = out / "sparse" / "0"
    s0.mkdir(parents=True, exist_ok=True)
    (s0 / "cameras.txt").write_text(f"1 PINHOLE {S} {S} {f:.6f} {f:.6f} {c0} {c0}\n", encoding="utf-8")
    (s0 / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if (sp / "gauge.txt").is_file():                          # the frame's meaning (spirula reads it), as E0 does
        (s0 / "gauge.txt").write_bytes((sp / "gauge.txt").read_bytes())
    ids, xyz, rgb, _ = pe.read_points(sp / "points3D.bin")     # the SfM points, no tracks: only for loading
    with open(s0 / "points3D.txt", "w", encoding="utf-8") as fp:
        for i, p, c in zip(ids, xyz, rgb):
            fp.write(f"{int(i)} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g} {int(c[0])} {int(c[1])} {int(c[2])} 0\n")
    info = {"job": str(job), "sparse": str(sp), "sky_masks": str(sky_dir), "holdout": a.holdout,
            "every": None if a.holdout else a.every, "offset": None if a.holdout else a.offset, "views": len(test),
            "faces": nid, "size": S, "focal": f, "fov_deg": 90, "floor_deg": a.floor_deg, "up": up.tolist(),
            "up_from": str(pano_json) if pano_json.is_file() else "cameras' mean up", "min_cover": a.min_cover,
            "labels": LABEL, "sec": round(time.time() - t0, 1), "items": rows}
    (out / "views.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    tot = {k: sum(r[k] for r in rows) for k in ("keep", "sky", "floor", "rest")}
    print(json.dumps({k: v for k, v in info.items() if k != "items"} | {"pixels": tot}, ensure_ascii=False))


if __name__ == "__main__":
    main()
