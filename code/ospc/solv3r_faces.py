"""Solv3R (offline, fp16, 16 calls) depth for chosen CasDiffMVS faces. For each reference face: views = ref + first N-1
sources of <data>/pair.txt (same as CasDiffMVS), long side 504. Metric scale = Sim(3) Umeyama of predicted camera
centres onto the COLMAP centres of those views (no depth ground truth used). Saves <out>/<id>.npz: depth (float16,
z-depth in COLMAP units, 504x504), conf (float16, Solv3R depth_conf), scale, ate_pct (camera fit, % of extent).
usage: python solv3r_faces.py --data <casdiff_input.py out> --out <dir> [--n 16] [--calls 16]"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=16); ap.add_argument("--calls", type=int, default=16)
a = ap.parse_args()
import solv3r.model as sm   # noqa: E402  (after --help)
from solv3r import Solv3R, load_images, cameras_from_pose_enc   # noqa: E402
sm.autocast = lambda: torch.autocast("cuda", dtype=torch.float16, cache_enabled=False)
DATA = Path(a.data); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
idx = {v: int(k) for k, v in json.load(open(DATA / "index.json"))["faces"].items()}
want = list(idx)
pairs = {}
with open(DATA / "pair.txt") as f:
    for _ in range(int(f.readline())):
        r = int(f.readline()); pairs[r] = [int(x) for x in f.readline().split()[1::2]]


def center(i):
    L = [l.rstrip() for l in open(DATA / "cams" / f"{i:08d}_cam.txt")]
    E = np.fromstring(" ".join(L[1:5]), np.float64, sep=" ").reshape(4, 4)
    return -E[:3, :3].T @ E[:3, 3]


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ S @ Vt; s = np.trace(np.diag(D) @ S) / Xc.var(0).sum(); return s, R, my - s * R @ mx


model = Solv3R.from_pretrained(); T = []
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    for k, fn in enumerate(want):
        rid = idx[fn]; o = OUT / f"{rid:08d}.npz"
        if o.exists(): continue
        vids = [rid] + pairs[rid][:a.n - 1]
        images = load_images([str(DATA / "images" / f"{v:08d}.jpg") for v in vids])
        torch.cuda.synchronize(); t0 = time.time()
        ctx = model.encode(images); z = model.solve(ctx, a.calls); pred = model.decode(z, ctx)
        c2w, K = cameras_from_pose_enc(pred["pose_enc"], (ctx.H, ctx.W))
        torch.cuda.synchronize(); T.append(time.time() - t0)
        Cp = c2w.double().cpu().numpy()[:, :3, 3]; Cr = np.array([center(v) for v in vids])
        s, R, t = umeyama(Cp, Cr); ext = np.linalg.norm(Cr.max(0) - Cr.min(0))
        ate = np.sqrt((((s * (R @ Cp.T)).T + t - Cr) ** 2).sum(1).mean()) / max(ext, 1e-9)
        d = pred["depth"][0, ..., 0].float().cpu().numpy() * s; c = pred["depth_conf"][0].float().cpu().numpy()
        np.savez_compressed(o, depth=d.astype(np.float16), conf=c.astype(np.float16), scale=s, ate_pct=100 * ate)
        print(f"{k + 1}/{len(want)} {fn} id {rid} {T[-1]:.2f}s scale {s:.3f} cam fit {100 * ate:.2f}% of extent {ext:.3f}", flush=True)
print(f"avg {np.mean(T) if T else 0:.2f}s per face, faces {len(T)}, max gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
