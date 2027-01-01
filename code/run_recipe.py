"""Run one of the paper's conditions from frames (or a video) to a trained splat.

  python run_recipe.py <frames folder or video> --recipe C3 --out <run folder> [--holdout test_views.txt]

<frames folder> holds cam0/ and cam1/ (the two lenses of a dual-fisheye 360 camera, frames taken at the same
times). The stages run in order and each is skipped when its result is in the run folder, so a stopped run goes on
where it stopped; --redo <stage> makes one again (and the ones after it). --until <stage> stops after it.

Tools (tools.toml beside this file, or flags): spirula (the trainer and SfM, see README), iopaint (LaMa for the
unseen sky; without it the panorama leaves that part to the plain fill), masking_python (the Python that has
masking/'s requirements; default this one).

--adopt kind=path uses a result made elsewhere instead of making it: frames, masks, masks_sfm, sky_masks, sfm
(the sparse/0 folder), geometry (a folder with normals/ and depths/).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:                     # Python 3.10
    import tomli as tomllib

from pipeline import stages

HERE = Path(__file__).resolve().parent
ORDER = list(stages.STAGES)
OUTPUT = {"frames": [], "masks": ["masks", "masks_sky"], "sfm": ["sfm"], "geometry": ["geometry"],
          "skypts": ["points/sky"], "groundpts": ["points/ground"],
          "dataset": ["train_dataset", "points/train", "points/cast"], "pano": ["sky_pano"], "seed": ["seed"],
          "train": ["train"]}


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_recipe(name: str) -> dict:
    p = Path(name)
    if not p.is_file():
        p = HERE / "recipes" / f"{name}.toml"
    r = tomllib.loads(p.read_text(encoding="utf-8"))
    if "base" in r:
        r = merge(load_recipe(str(p.parent / r.pop("base"))), r)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="frames folder (cam0/, cam1/) or a video")
    ap.add_argument("--recipe", required=True, help="C0, C1, C2, C3 or a .toml file")
    ap.add_argument("--out", required=True, help="run folder")
    ap.add_argument("--holdout", help="test views, one image name a line (cam0/00155.jpg): left out of training "
                                      "and not read by the sky tools")
    ap.add_argument("--iterations", type=int, help="training steps (default the recipe's 30000)")
    ap.add_argument("--tools", default=str(HERE / "tools.toml"))
    ap.add_argument("--spirula")
    ap.add_argument("--iopaint")
    ap.add_argument("--masking-python")
    ap.add_argument("--python", help="Python for the sky tools (default this one)")
    ap.add_argument("--adopt", action="append", default=[], metavar="KIND=PATH")
    ap.add_argument("--redo", choices=ORDER, help="make this stage and the ones after it again")
    ap.add_argument("--until", choices=ORDER, help="stop after this stage")
    a = ap.parse_args()

    recipe = load_recipe(a.recipe)
    tools = tomllib.loads(Path(a.tools).read_text(encoding="utf-8")) if Path(a.tools).is_file() else {}
    for k in ("spirula", "iopaint", "masking_python", "python"):
        if getattr(a, k):
            tools[k] = getattr(a, k)
    adopt = dict(x.split("=", 1) for x in a.adopt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run_recipe.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if a.redo:
        for s in ORDER[ORDER.index(a.redo):]:
            for d in (out / x for x in OUTPUT[s]):
                if d.exists():
                    shutil.move(str(d), str(d) + f".old-{time.strftime('%Y%m%d-%H%M%S')}")
                    log(f"[{s}] moved aside for --redo: {d}")
    (out / "recipe.json").write_text(json.dumps({"recipe": recipe, "source": a.source, "holdout": a.holdout,
                                                 "adopt": adopt, "iterations": a.iterations}, indent=1), encoding="utf-8")
    R = stages.Run(recipe, out, Path(a.source), tools, Path(a.holdout) if a.holdout else None, adopt,
                   a.iterations, log)
    log(f"recipe {recipe['name']} ({recipe['title']}) -> {out}")
    for s in ORDER:
        t0 = time.time()
        stages.STAGES[s](R)
        log(f"[{s}] {time.time() - t0:.0f} s")
        if s == a.until:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
