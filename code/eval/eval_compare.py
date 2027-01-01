r"""two conditions on the same test views, paired per view (plan section 5, statistics).

usage: python -I eval_compare.py <A prefix> <B prefix> [--out table.csv] [--n 1000] [--seed 0]
       (prefixes as given to eval_metrics.py; several scenes: --scenes A1,B1 A2,B2 ... instead, views pooled)

For each metric: the per-view values of A and B (their faces pooled), the mean of B - A over the views both have,
and a 95 % bootstrap interval of that mean (views resampled with replacement, --n times, percentile).
'sure' = the interval does not hold 0: only then may the text say B is better or worse.
"""
from __future__ import annotations

import argparse, csv, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))     # -I leaves the script's folder off sys.path
from eval_metrics import pool  # noqa: E402

METRICS = [("psnr_keep", "+"), ("psnr_nonsky", "+"), ("psnr_floor", "+"), ("psnr_rest", "+"), ("psnr_sky", "+"),
           ("ssim_nonsky", "+"), ("ssim_floor", "+"), ("ssim_sky", "+"), ("lpips_nonsky", "-"), ("lpips_floor", "-"),
           ("lpips_sky", "-"), ("hf_floor", "~1"), ("floor_opacity", "+"), ("sky_leak", "-")]


def per_view(prefix: str, scene: str = "") -> dict[str, dict]:
    faces = [json.loads(ln) for ln in Path(prefix + ".faces.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    by = {}
    for f in faces:
        by.setdefault(f"{scene}{f['view']}", []).append(f)
    return {v: pool(fs) for v, fs in by.items()}


def boot(d: np.ndarray, n: int, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--scenes", nargs="+", help="A,B prefix pairs, one per scene")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pairs = [p.split(",") for p in a.scenes] if a.scenes else [(a.a, a.b)]
    A, B = {}, {}
    for k, (pa, pb) in enumerate(pairs):
        tag = f"{k}:" if len(pairs) > 1 else ""
        A |= per_view(pa, tag)
        B |= per_view(pb, tag)
    views = sorted(set(A) & set(B))
    if len(views) < len(set(A) | set(B)):
        print(f"note: {len(set(A) | set(B)) - len(views)} views only in one condition, left out")
    rng = np.random.default_rng(a.seed)
    rows = []
    for m, better in METRICS:
        ok = [v for v in views if A[v].get(m) is not None and B[v].get(m) is not None
              and math.isfinite(A[v][m]) and math.isfinite(B[v][m])]
        if not ok:
            continue
        xa = np.array([A[v][m] for v in ok])
        xb = np.array([B[v][m] for v in ok])
        d = xb - xa
        lo, hi = boot(d, a.n, rng)
        rows.append({"metric": m, "better": better, "views": len(ok), "A": xa.mean(), "B": xb.mean(),
                     "diff": d.mean(), "lo": lo, "hi": hi, "sure": lo > 0 or hi < 0})
    if not rows:
        raise SystemExit("no view in both conditions")
    print(f"{'metric':15s} {'views':>5s} {'A':>9s} {'B':>9s} {'B-A':>9s}   95 % CI")
    for r in rows:
        print(f"{r['metric']:15s} {r['views']:5d} {r['A']:9.4f} {r['B']:9.4f} {r['diff']:+9.4f}   "
              f"[{r['lo']:+.4f}, {r['hi']:+.4f}]{'  *' if r['sure'] else ''}   ({r['better']})")
    print("* = interval does not hold 0;  (+) higher is better, (-) lower is better, (~1) closer to 1 is better")
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0]) + ["A_prefix", "B_prefix"])
            w.writeheader()
            for r in rows:
                w.writerow(r | {"A_prefix": ";".join(p[0] for p in pairs), "B_prefix": ";".join(p[1] for p in pairs)})


if __name__ == "__main__":
    main()
