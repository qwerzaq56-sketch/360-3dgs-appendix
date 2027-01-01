r"""A sky mask folder against the hand-drawn sky truth of 0022 (12 crops of 768 px, cam0, white = sky).
usage: python sky_truth.py <truth folder: manifest.json, images_masks/> <sky mask folder with cam0\ (white = sky)> [--json out.json]
prints pooled IoU, extra (mask sky where truth is not, % of truth non-sky) and missed (% of truth sky), per crop."""
import argparse, json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth")
    ap.add_argument("masks")
    ap.add_argument("--json")
    a = ap.parse_args()
    TRUTH = Path(a.truth)
    m = json.loads((TRUTH / "manifest.json").read_text(encoding="utf-8"))
    cam = Path(a.masks) / "cam0"
    tp = fp = fn = tn = 0
    rows = []
    for c in m["crops"]:
        t = cv2.imread(str(TRUTH / "images_masks" / f"{c['name']}.png"), cv2.IMREAD_GRAYSCALE) > 127
        p = next((q for q in (cam / f"{c['image']}.png", cam / f"{Path(c['image']).stem}.png") if q.is_file()), None)
        if p is None:
            raise SystemExit(f"no mask for {c['image']} in {cam}")
        full = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        s = full[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] > 127
        a_, b_, c_, d_ = (int(v) for v in ((s & t).sum(), (s & ~t).sum(), (~s & t).sum(), (~s & ~t).sum()))
        tp, fp, fn, tn = tp + a_, fp + b_, fn + c_, tn + d_
        rows.append({"crop": c["name"], "iou": round(a_ / max(a_ + b_ + c_, 1), 4),
                     "extra_pct": round(100 * b_ / max(b_ + d_, 1), 2), "missed_pct": round(100 * c_ / max(a_ + c_, 1), 2)})
    out = {"masks": str(a.masks), "iou": round(tp / (tp + fp + fn), 4), "extra_pct": round(100 * fp / (fp + tn), 2),
           "missed_pct": round(100 * fn / (tp + fn), 2), "extra_all_pct": round(100 * fp / (tp + fp + fn + tn), 2),
           "missed_all_pct": round(100 * fn / (tp + fp + fn + tn), 2), "crops": rows}
    for r in rows:
        print(f"{r['crop']:22s} IoU {r['iou']:.3f}  extra {r['extra_pct']:5.2f} %  missed {r['missed_pct']:5.2f} %")
    print(f"pooled IoU {out['iou']:.4f}  extra {out['extra_pct']:.2f} %  missed {out['missed_pct']:.2f} %"
          f"  (of all pixels: extra {out['extra_all_pct']:.2f} %  missed {out['missed_all_pct']:.2f} %)")
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
