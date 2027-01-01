"""Starting points from another method's dense points (the paper's A3: COLMAP MVS, A6: RoMa), thinned as the paper did.

  python seed_from_points.py <run folder> <points.ply>

The points take the place of the depth points: one per voxel (the same voxel rule, camera height / 13), the voxel
grown until they and the SfM points fit the seed budget (75 % of the splat cap), no sky or colour check. Writes
<run folder>/seed/seed.ply (SfM points first), which run_recipe.py then trains from. CPU only. See ABLATIONS.md.
"""
import argparse
import json
from pathlib import Path

from pipeline.sb import seedpts as sd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a C3 run folder made with --until pano")
    ap.add_argument("points", help="binary PLY with x y z and red green blue")
    ap.add_argument("--cap", type=int, default=2_000_000, help="splat cap of the training")
    ap.add_argument("--view", help="training dataset (default <run>/train_dataset)")
    a = ap.parse_args()
    view = Path(a.view) if a.view else Path(a.run) / "train_dataset"
    out = Path(a.run) / "seed" / "seed.ply"
    sd.SKY_MAX = 2.0        # a share is at most 1: the sky check keeps every point
    info = sd.make(view, view / "depths", out, walls=True, colour=False, cap=a.cap, points=Path(a.points))
    if info.get("skipped"):
        raise SystemExit(info["note"])
    (out.parent / "stats.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"{info['points']:,} points ({info['sfm']:,} SfM) -> {out}")


if __name__ == "__main__":
    main()
