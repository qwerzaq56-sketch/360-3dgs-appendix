r"""Region metrics of one render of the test views.

usage: python -I eval_metrics.py <views folder (eval_views.py)> <render folder (spirula render --out)> <out prefix>
       [--label C0] [--lpips]

reads   <views>/views.json, images/<name>.png (truth), eval_masks/<name>.png (regions)
        <render>/render/<name>.png, <render>/alpha/<name>.png (1 - transmittance)
writes  <prefix>.faces.jsonl   per face: sums, so views and scenes pool exactly (eval_compare.py reads this)
        <prefix>.views.csv     per test view (its faces pooled)
        <prefix>.json          the whole render: pooled over every face, and the mean over views

regions: keep (all scored), nonsky (floor + rest), floor, rest, sky
  PSNR   from the region's pixel MSE (RGB, 0..1)
  SSIM   the render filled with the truth outside the region, then the SSIM map (11 px Gaussian, sigma 1.5, per
         channel) averaged over the region
  LPIPS  the same fill, the spatial LPIPS (alex) map averaged over the region; only with --lpips (needs `lpips`:
         run on CPU torch, about 0.26 s a call, ~3 min more per 120 faces)
  HF     floor detail: sum |LoG_1 * render|^2 / sum |LoG_1 * truth|^2 over the floor eroded by 3 px (gray, sigma 1)
  A      coverage (rendered alpha): floor opacity = median over the floor, sky leak = mean over the sky
The truth and masks are resized to the render when the render is smaller (training resolution divisor).
"""
from __future__ import annotations

import argparse, csv, json, math
from pathlib import Path

import cv2
import numpy as np

REGIONS = ("keep", "nonsky", "floor", "rest", "sky")
LABEL = {"sky": 85, "floor": 170, "rest": 255}


def regions(lab: np.ndarray) -> dict[str, np.ndarray]:
    sky, floor, rest = lab == LABEL["sky"], lab == LABEL["floor"], lab == LABEL["rest"]
    return {"keep": sky | floor | rest, "nonsky": floor | rest, "floor": floor, "rest": rest, "sky": sky}


def ssim_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """x, y float32 HxWx3 in 0..1 -> HxW SSIM (mean over channels)."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = lambda a: cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return m.mean(2)


def log_energy(gray: np.ndarray) -> np.ndarray:
    return cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F, ksize=1) ** 2


class Lpips:
    def __init__(self):
        import lpips, torch  # noqa: E401
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(self.dev).eval()

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        t = lambda a: self.torch.from_numpy(a).permute(2, 0, 1)[None].to(self.dev) * 2 - 1  # noqa: E731
        with self.torch.no_grad():
            return self.net(t(x), t(y))[0, 0].cpu().numpy()


def face_sums(gt, rd, alpha, reg, lp=None) -> dict:
    """Additive sums for one face: per region n, sse, ssim, lpips, alpha histogram; floor HF parts."""
    out = {}
    err = ((rd - gt) ** 2).mean(2)
    for r in REGIONS:
        m = reg[r]
        n = int(m.sum())
        d = {"n": n, "sse": float(err[m].sum())}
        if n:
            fill = np.where(m[..., None], rd, gt)
            d["ssim"] = float(ssim_map(fill, gt)[m].sum())
            if lp:
                d["lpips"] = float(lp(fill, gt)[m].sum())
            d["ahist"] = np.bincount(alpha[m], minlength=256).tolist()
        out[r] = d
    fl = cv2.erode(reg["floor"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if fl.any():
        g = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)  # noqa: E731
        out["hf"] = {"num": float(log_energy(g(rd))[fl].sum()), "den": float(log_energy(g(gt))[fl].sum()),
                     "n": int(fl.sum())}
    return out


def pool(faces: list[dict]) -> dict:
    """Sums of several faces -> metrics."""
    out = {}
    for r in REGIONS:
        n = sum(f[r]["n"] for f in faces)
        out[f"n_{r}"] = n
        if not n:
            continue
        mse = sum(f[r]["sse"] for f in faces) / n
        out[f"psnr_{r}"] = 10 * math.log10(1 / mse) if mse > 0 else float("inf")
        out[f"ssim_{r}"] = sum(f[r].get("ssim", 0) for f in faces) / n
        if all("lpips" in f[r] for f in faces if f[r]["n"]):
            out[f"lpips_{r}"] = sum(f[r].get("lpips", 0) for f in faces) / n
        h = np.sum([f[r]["ahist"] for f in faces if f[r]["n"]], axis=0)
        out[f"alpha_mean_{r}"] = float((h * np.arange(256)).sum() / h.sum() / 255)
        out[f"alpha_median_{r}"] = float(np.searchsorted(np.cumsum(h), h.sum() / 2) / 255)
    hf = [f["hf"] for f in faces if "hf" in f]
    if hf and sum(x["den"] for x in hf) > 0:
        out["hf_floor"] = sum(x["num"] for x in hf) / sum(x["den"] for x in hf)
    out["floor_opacity"] = out.get("alpha_median_floor")
    out["sky_leak"] = out.get("alpha_mean_sky")
    return out


def read_render(render: Path, name: str):
    rd = cv2.imread(str(render / "render" / (name + ".png")), cv2.IMREAD_COLOR)
    al = cv2.imread(str(render / "alpha" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
    if rd is None or al is None:
        raise SystemExit(f"no render or alpha for {name} in {render}")
    return rd, al


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("render")
    ap.add_argument("out")
    ap.add_argument("--label", default="")
    ap.add_argument("--lpips", action="store_true")
    a = ap.parse_args()
    V, Rn, out = Path(a.views), Path(a.render), Path(a.out)
    info = json.loads((V / "views.json").read_text(encoding="utf-8"))
    lp = Lpips() if a.lpips else None
    out.parent.mkdir(parents=True, exist_ok=True)
    faces = []
    with open(str(out) + ".faces.jsonl", "w", encoding="utf-8") as fj:
        for k, it in enumerate(info["items"]):
            rd, al = read_render(Rn, it["name"])
            gt = cv2.imread(str(V / "images" / (it["name"] + ".png")), cv2.IMREAD_COLOR)
            lab = cv2.imread(str(V / "eval_masks" / (it["name"] + ".png")), cv2.IMREAD_GRAYSCALE)
            if gt.shape[:2] != rd.shape[:2]:
                gt = cv2.resize(gt, rd.shape[1::-1], interpolation=cv2.INTER_AREA)
                lab = cv2.resize(lab, rd.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            s = face_sums(gt.astype(np.float32) / 255, rd.astype(np.float32) / 255, al, regions(lab), lp)
            rec = {"name": it["name"], "view": it["view"], "face": it["face"], **s}
            faces.append(rec)
            fj.write(json.dumps(rec) + "\n")
            print(f"\r{k + 1}/{len(info['items'])} faces", end="", flush=True)
    print()
    views = {}
    for f in faces:
        views.setdefault(f["view"], []).append(f)
    rows = [{"view": v, **pool(fs)} for v, fs in views.items()]
    cols = ["view"] + sorted({c for r in rows for c in r if c != "view"})
    with open(str(out) + ".views.csv", "w", newline="", encoding="utf-8") as fc:
        w = csv.DictWriter(fc, cols)
        w.writeheader()
        w.writerows(rows)
    keys = [c for c in cols if c != "view" and not c.startswith("n_")]
    mean = {c: float(np.mean([r[c] for r in rows if r.get(c) is not None and math.isfinite(r[c])]))
            for c in keys if any(r.get(c) is not None for r in rows)}
    res = {"label": a.label, "views_dir": str(V), "render": str(Rn), "views": len(rows), "faces": len(faces),
           "lpips": bool(lp), "pooled": pool(faces), "view_mean": mean}
    (Path(str(out) + ".json")).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    p = res["pooled"]
    show = ["psnr_keep", "psnr_nonsky", "psnr_floor", "psnr_rest", "psnr_sky", "ssim_nonsky", "lpips_nonsky",
            "hf_floor", "floor_opacity", "sky_leak"]
    print("  ".join(f"{k} {p[k]:.4g}" for k in show if p.get(k) is not None))


if __name__ == "__main__":
    main()
