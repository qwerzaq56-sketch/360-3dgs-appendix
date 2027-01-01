"""Points of the ground reference surface: CasDiffMVS depth where it is confident, Solv3R depth on the floor it left.

Per pinhole face: CasDiffMVS where the last-stage confidence >= 0.5 (in the lens, not masked, not sky); else, on floor
pixels, k x Solv3R. k = median CasDiffMVS / Solv3R over that face's confident floor pixels (>= 2,000), else the scene's.
Floor = not sky, ray more than views.json's floor_deg under the horizon. Then every 3rd pixel back to 3D and one point
per voxel (the mean). Next step: ref_normals.py."""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository
from eval.eval_views import fish_project, read_cameras, read_frames   # noqa: E402
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--views", required=True, help="eval_views.py out (views.json: up, floor angle)")
ap.add_argument("--sparse", required=True, help="SfM model, sparse/0"); ap.add_argument("--sky-masks", required=True)
ap.add_argument("--face-masks", required=True, help="masks/ of mvs_faces.py")
ap.add_argument("--mvs", required=True, help="casdiff_input.py out"); ap.add_argument("--casdiff", required=True, help="casdiff_run.py out")
ap.add_argument("--solv3r", required=True, help="solv3r_faces.py out")
ap.add_argument("--voxel", type=float, required=True, help="SfM units; the paper: 0.0114521902 (0022), 0.0017255994 (0015), about h_c / 13")
ap.add_argument("--maps", required=True, help="out: per-face depth"); ap.add_argument("--out", required=True, help="out: seed.ply + stats.json for ref_normals.py")
ap.add_argument("--check", help="npz with q (n,3): points of another source to compare the floor with (the paper: RoMa)")
a = ap.parse_args()
SO, OUTD, SEED = Path(a.solv3r), Path(a.maps), Path(a.out); OUTD.mkdir(parents=True, exist_ok=True); SEED.mkdir(parents=True, exist_ok=True)
MVS, V17, MASKS, SP, SKY = Path(a.mvs), Path(a.casdiff), Path(a.face_masks), Path(a.sparse), Path(a.sky_masks)
VJ = json.load(open(Path(a.views) / "views.json", encoding="utf8"))
UP = np.array(VJ["up"]); FD = VJ["floor_deg"]
fcams = read_cameras(SP / "cameras.bin"); frames = {f[0]: f for f in read_frames(SP / "images.bin")}
VOX = a.voxel; ROMA = np.load(a.check)["q"] if a.check else np.zeros((0, 3))
faces = {int(k): v for k, v in json.load(open(MVS / "index.json"))["faces"].items()}
LT = np.log(1.05); ST = 3


def cam(rid):
    L = [l.strip() for l in open(MVS / "cams" / f"{rid:08d}_cam.txt")]
    E = np.array(" ".join(L[1:5]).split(), float).reshape(4, 4); K = np.array(" ".join(L[7:10]).split(), float).reshape(3, 3)
    return E[:3, :3], E[:3, 3], K


def read_map(p):
    """CasDiffMVS map: .pfm as the repository writes it, or a .npz copy (key a; confidences as uint8 x 255)."""
    if p.with_suffix(".npz").exists():
        m = np.load(p.with_suffix(".npz"))["a"]; return m.astype(np.float32) / 255 if m.dtype == np.uint8 else m.astype(np.float32)
    with open(p.with_suffix(".pfm"), "rb") as f:
        assert f.readline().strip() == b"Pf"
        w, h = map(int, f.readline().split()); e = "<f4" if float(f.readline()) < 0 else ">f4"
        return np.flipud(np.frombuffer(f.read(), e, w * h).reshape(h, w)).astype(np.float32)


def face(rid):
    fn = faces[rid]; name = fn.rsplit("_f", 1)[0] + ".jpg"
    im = cv2.imread(str(MVS / "images" / f"{rid:08d}.jpg")); H, W = im.shape[:2]; lens = im.max(2) > 8
    km = cv2.imread(str(MASKS / (fn + ".png")), 0)
    keep = cv2.resize(km, (W, H), interpolation=cv2.INTER_NEAREST) > 127
    R, t, K = cam(rid); fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    vv, uu = np.mgrid[0:H, 0:W]
    dc = np.stack([(uu + 0.5 - cx) / fx, (vv + 0.5 - cy) / fy, np.ones_like(uu, float)], -1).reshape(-1, 3)
    dwn = dc @ R; dwn /= np.linalg.norm(dwn, axis=1, keepdims=True)
    _, Ri, ti, _, ci = frames[name]
    fu, fv, ok = fish_project(dwn @ Ri.T, fcams[ci])
    sk = cv2.imread(str(SKY / (name + ".png")), 0)
    iu = np.clip(np.floor(fu * sk.shape[1] / fcams[ci][1]).astype(int), 0, sk.shape[1] - 1)
    iv = np.clip(np.floor(fv * sk.shape[0] / fcams[ci][2]).astype(int), 0, sk.shape[0] - 1)
    sky = (ok & (sk[iv, iu] > 127)).reshape(H, W)
    ang = np.degrees(np.arcsin(np.clip(-(dwn @ UP), -1, 1))).reshape(H, W)
    floor = lens & keep & ~sky & (ang > FD)
    d = cv2.resize(read_map(V17 / "depth_est" / f"{rid:08d}"), (W, H), interpolation=cv2.INTER_NEAREST)
    c = cv2.resize(read_map(V17 / "conf2" / f"{rid:08d}"), (W, H), interpolation=cv2.INTER_NEAREST)
    sd = cv2.resize(np.load(SO / f"{rid:08d}.npz")["depth"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return fn, name, H, W, lens, keep, sky, floor, d, (d > 0) & (c >= 0.5), sd, (fx, fy, cx, cy, R, t)


ids = sorted(faces)
# frame check: face centre vs training frame centre
off = []
for rid in ids[::50]:
    R, t, _ = cam(rid); name = faces[rid].rsplit("_f", 1)[0] + ".jpg"; _, Ri, ti, _, _ = frames[name]
    off.append(np.linalg.norm(-R.T @ t - (-Ri.T @ ti)))
print(f"face vs train centre offset: median {np.median(off):.5f}, max {np.max(off):.5f}", flush=True)
LR = []
for rid in ids:
    fn, name, H, W, lens, keep, sky, floor, d, hi, sd, _ = face(rid)
    k_ = hi & floor & (sd > 0)
    if k_.any(): LR.append(np.log(d[k_] / sd[k_])[::50])
gk = float(np.median(np.concatenate(LR))); k = float(np.exp(gk)); print(f"scene factor k = {k:.5f} (log {gk:+.2%})", flush=True)
S = {"cd": [], "s3": []}; cnt = {"floor": 0, "cd": 0, "s3": 0}; nfp = 0
acc = [[], [], [], []]; tot = {1: 0, 2: 0}; ZC = 6; nkf = 0; KF = []


def reduce(kk, s, c, sr):
    u, inv = np.unique(kk, return_inverse=True)
    Sx = np.zeros((len(u), 3)); np.add.at(Sx, inv, s)
    return u, Sx, np.bincount(inv, weights=c), np.bincount(inv, weights=sr)


for n_, rid in enumerate(ids):
    fn, name, H, W, lens, keep, sky, floor, d, hi, sd, (fx, fy, cx, cy, R, t) = face(rid)
    ref = np.zeros((H, W), np.float32); src = np.zeros((H, W), np.uint8)
    use_cd = hi & lens & keep & ~sky; ref[use_cd] = d[use_cd]; src[use_cd] = 1
    fill = floor & ~hi & (sd > 0)
    kk = hi & floor & (sd > 0)   # per-face factor, else the scene's
    kf = float(np.exp(np.median(np.log(d[kk] / sd[kk])))) if kk.sum() >= 2000 else k
    nkf += kk.sum() >= 2000; KF.append(kf)
    ref[fill] = kf * sd[fill]; src[fill] = 2
    np.savez_compressed(OUTD / f"{rid:08d}.npz", depth=ref.astype(np.float16), src=src)
    cnt["floor"] += floor.sum(); cnt["cd"] += (floor & (src == 1)).sum(); cnt["s3"] += (floor & (src == 2)).sum()
    # optional check: points in front, z-buffer on ZC px cells, keep points within 2 % of the cell's nearest
    zc = ROMA @ R.T + t; o = zc[:, 2] > 1e-6
    u = np.floor(fx * zc[o, 0] / zc[o, 2] + cx).astype(int); v = np.floor(fy * zc[o, 1] / zc[o, 2] + cy).astype(int); z = zc[o, 2]
    inn = (u >= 0) & (u < W) & (v >= 0) & (v < H); u, v, z = u[inn], v[inn], z[inn]
    if len(z):
        cell = (v // ZC) * (W // ZC + 1) + u // ZC
        zmin = np.full(cell.max() + 1, np.inf); np.minimum.at(zmin, cell, z)
        vis = z <= zmin[cell] * 1.02
        f = vis & floor[v, u]; u2, v2, z2 = u[f], v[f], z[f]; nfp += len(z2)
        for s_, key in ((1, "cd"), (2, "s3")):
            mm = src[v2, u2] == s_; S[key].append(np.log(ref[v2, u2][mm] / z2[mm]))
    # seed points
    dd = ref[::ST, ::ST]; ss = src[::ST, ::ST]; vv, uu = np.mgrid[0:H:ST, 0:W:ST]; m = dd > 0
    for s_ in (1, 2): tot[s_] += int((ss[m] == s_).sum())
    zz = dd[m]; X = np.stack([(uu[m] + 0.5 - cx) / fx * zz, (vv[m] + 0.5 - cy) / fy * zz, zz], 1)
    P = (X - t) @ R
    q = np.floor(P / VOX).astype(np.int64); key = (q[:, 0] + 2**20) * 2**42 + (q[:, 1] + 2**20) * 2**21 + (q[:, 2] + 2**20)
    r = reduce(key, P, np.ones(len(P)), (ss[m] == 2).astype(float))
    for a_, b_ in zip(acc, r): a_.append(b_)
    if len(acc[0]) >= 40 or n_ == len(ids) - 1:
        r = reduce(np.concatenate(acc[0]), np.concatenate(acc[1]), np.concatenate(acc[2]), np.concatenate(acc[3]))
        acc = [[x] for x in r]
        print(n_ + 1, "faces, voxels", len(r[0]), flush=True)
lines = [f"scene factor k = {k:.5f} (log {gk:+.2%}), faces {len(ids)}, floor px {cnt['floor']:,}",
         f"floor covered: CasDiff {cnt['cd'] / cnt['floor']:.1%}, Solv3R fill {cnt['s3'] / cnt['floor']:.1%}, none {1 - (cnt['cd'] + cnt['s3']) / cnt['floor']:.1%}",
         f"per-face k on {nkf} faces (others global): quartiles {np.percentile(KF, [10, 25, 50, 75, 90]).round(4).tolist()}",
         f"check floor points (z-buffered {ZC} px, 2 %) {nfp:,}"]
for key, nm in (("cd", "CasDiff part"), ("s3", "Solv3R fill")):
    e = np.concatenate(S[key]) if S[key] else np.zeros(0)
    if not len(e): continue
    lines.append(f"  {nm}: {(np.abs(e) < LT).mean():.1%} in 5% / |med| {np.median(np.abs(e)):.2%} / signed med {np.median(e):+.2%} (n {len(e):,})")
e = np.concatenate(S["cd"] + S["s3"]) if ROMA.size else np.zeros(0)
if len(e): lines.append(f"  all floor ref: {(np.abs(e) < LT).mean():.1%} in 5% / |med| {np.median(np.abs(e)):.2%} (n {len(e):,})")
txt = "\n".join(lines); print(txt); (OUTD / "summary.txt").write_text(txt, encoding="utf8")
json.dump({"k": k, "solv3r_dir": str(SO), "casdiff_dir": str(V17), "conf_threshold": 0.5,
           "k_mode": "per face (>= 2000 CasDiff-confident floor px), else global",
           "src_codes": {"0": "none", "1": "CasDiffMVS", "2": "Solv3R x k (floor only)"}}, open(OUTD / "summary.json", "w"), indent=1)
u, Sx, C, SR = (a_[0] for a_ in acc)
P = (Sx / C[:, None]).astype(np.float32)
hdr = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
(SEED / "seed.ply").write_bytes(hdr.encode() + P.tobytes())
st = {"sfm": 0, "voxel": VOX, "source": str(OUTD), "stride": ST, "points": len(P),
      "voxels_mostly_solv3r": int((SR / C > 0.5).sum()), "px_casdiff": tot[1], "px_solv3r": tot[2]}
(SEED / "stats.json").write_text(json.dumps(st, indent=1), encoding="utf8"); print(st)
