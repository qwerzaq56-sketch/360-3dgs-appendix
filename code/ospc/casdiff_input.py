"""Build a CasDiffMVS 'general' input (images/%08d.jpg, cams/%08d_cam.txt, pair.txt) from the pinhole faces of
mvs_faces.py, after `colmap image_undistorter` (images/ + sparse/, same frame as the training).
Sources per reference face: faces of OTHER images whose optical axis is within AXIS deg of the reference's and whose
centre is not the same point, nearest centre first, --nsrc of them (the paper: 17 views = the face + 16).
Depth range per face: z of the sparse points that project inside the face, 1 / 99 % -> x0.7 / x1.5; too few points
-> the median range of the faces that have enough. Writes index.json mapping the new ids -> face names."""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("diffmvs", help="the DiffMVS / CasDiffMVS repository"); ap.add_argument("dense", help="images/ + sparse/ of the faces")
ap.add_argument("out"); ap.add_argument("--nsrc", type=int, default=16, help="source views per face")
ap.add_argument("--targets", default="ALL", help="cam0/01055,... : the faces of these frames only")
a = ap.parse_args()
sys.path.insert(0, a.diffmvs)
from colmap_input import read_model, quaternion_to_rotation_matrix  # noqa: E402
DN, OUT, TARGETS = Path(a.dense), Path(a.out), a.targets.split(",")
AXIS, NSRC = 45.0, a.nsrc
cams, images, pts = read_model(str(DN / "sparse"), ".bin" if (DN / "sparse" / "images.bin").exists() else ".txt")
names = [im.name for im in images]
R = np.stack([quaternion_to_rotation_matrix(im.qvec) for im in images]); T = np.stack([im.tvec for im in images])
C = -np.einsum("nji,nj->ni", R, T); Z = R[:, 2, :]          # centres, optical axes (world)
P = np.stack([p.xyz for p in pts.values()])
K = {}
for cid, c in cams.items():
    fx, fy, cx, cy = c.params[:4]
    K[cid] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]); W, H = c.width, c.height


def drange(i):
    zc = P @ R[i].T + T[i]; z = zc[:, 2]; ok = z > 1e-6
    k = K[images[i].camera_id]
    u = k[0, 0] * zc[ok, 0] / z[ok] + k[0, 2]; v = k[1, 1] * zc[ok, 1] / z[ok] + k[1, 2]
    zz = z[ok][(u >= 0) & (u < W) & (v >= 0) & (v < H)]
    if len(zz) < 30: return None
    return float(np.percentile(zz, 1) * 0.7), float(np.percentile(zz, 99) * 1.5)


refs = [i for i, n in enumerate(names) if TARGETS == ["ALL"] or any(n.startswith(t + "_f") for t in TARGETS)]
print("refs", [names[i] for i in refs])
pairs = {}
for i in refs:
    stem = names[i].rsplit("_f", 1)[0]
    ang = np.degrees(np.arccos(np.clip(Z @ Z[i], -1, 1)))
    d = np.linalg.norm(C - C[i], axis=1)
    cand = [j for j in np.argsort(d) if ang[j] < AXIS and not names[j].startswith(stem + "_f") and d[j] > 1e-6]
    pairs[i] = cand[:NSRC]
used = sorted(set(refs) | {j for v in pairs.values() for j in v})
new = {o: n for n, o in enumerate(used)}
rng = {i: drange(i) for i in used}
good = [r for r in rng.values() if r]
fallback = (float(np.median([r[0] for r in good])), float(np.median([r[1] for r in good])))
(OUT / "images").mkdir(parents=True, exist_ok=True); (OUT / "cams").mkdir(exist_ok=True)
for o in used:
    n = new[o]; dmin, dmax = rng[o] or fallback
    e = np.eye(4); e[:3, :3] = R[o]; e[:3, 3] = T[o]
    k = K[images[o].camera_id]
    with open(OUT / "cams" / f"{n:08d}_cam.txt", "w") as f:
        f.write("extrinsic\n" + "\n".join(" ".join(str(x) for x in row) for row in e) + "\n\nintrinsic\n")
        f.write("\n".join(" ".join(str(x) for x in row) for row in k) + f"\n\n{dmin} {dmax}\n")
    dst = OUT / "images" / f"{n:08d}.jpg"
    if not dst.exists(): shutil.copyfile(DN / "images" / names[o], dst)
with open(OUT / "pair.txt", "w") as f:
    f.write(f"{len(refs)}\n")
    for i in refs:
        f.write(f"{new[i]}\n{len(pairs[i])} " + " ".join(f"{new[j]} {1.0 - 0.01 * r:.3f}" for r, j in enumerate(pairs[i])) + "\n")
json.dump({"faces": {new[o]: names[o] for o in used}, "refs": [new[i] for i in refs],
           "ranges": {names[o]: rng[o] or fallback for o in used}, "pairs": {names[i]: [names[j] for j in pairs[i]] for i in refs}},
          open(OUT / "index.json", "w"), indent=1)
for i in refs:
    print(names[i], "range", rng[i], "src", [names[j] for j in pairs[i][:4]], "...")
print("faces written", len(used), "fallback range", fallback)
