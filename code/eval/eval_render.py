r"""Render a trained model from the test-view cube faces (eval_views.py).

usage: python eval_render.py <run folder> <views folder> <out folder> [--model splat.ply] [--spirula exe]

The command is the one the paper's evaluation ran (the batch tool's render arguments for the training):

  spirula render 360-camera --data <views> [--sky-pano <run>/sky_pano/sky_pano_train.jpg --sky-alpha-weight 0.1
      --sky-erode 4 --sky-band 12] --load-normals 0 --load-depths 0 --lang en --init-ply <splat.ply> --out <out>
      --images all

C1 and C3 render against the background they trained with; C0 and C2 render on black. Writes the renders (Spirula) and <out>/eval_render.json. The model's frame must be the dataset's: refused when the
training centred or scaled the scene.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:     # Python 3.10
    import tomli as tomllib


def identity(transform: Path) -> bool:
    t = json.loads(transform.read_text(encoding="utf-8"))["train_from_world"]
    return (abs(t["scale"] - 1) < 1e-9 and all(abs(x) < 1e-9 for x in t["translation"])
            and all(abs(x - (i % 4 == 0)) < 1e-9 for i, x in enumerate(t["rotation"]["matrix_3x3_flat_row_major"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("views")
    ap.add_argument("out")
    ap.add_argument("--model")
    ap.add_argument("--spirula")
    a = ap.parse_args()
    run, views, out = Path(a.run), Path(a.views).resolve(), Path(a.out).resolve()
    recipe = json.loads((run / "recipe.json").read_text(encoding="utf-8"))["recipe"]
    exe = a.spirula
    if not exe:
        tools = Path(__file__).resolve().parents[1] / "tools.toml"
        exe = tomllib.loads(tools.read_text(encoding="utf-8"))["spirula"] if tools.is_file() else "spirula"
    model = Path(a.model) if a.model else max((run / "train").rglob("splat.ply"), key=lambda p: p.stat().st_mtime)
    tf = model.parent.parent / "scene_transform.json"
    if tf.is_file() and not identity(tf):
        raise SystemExit(f"{tf}: the training moved the scene; the cube cameras are in the dataset's frame")
    t = recipe["train"]
    args = [exe, "render", t["preset"], "--data", str(views)]
    if recipe["sky_pano"]["on"]:
        args += ["--sky-pano", str(run / "sky_pano" / "sky_pano_train.jpg"), "--sky-alpha-weight",
                 str(t["sky_alpha_weight"]), "--sky-erode", str(t["sky_erode"]), "--sky-band", str(t["sky_band"])]
    args += ["--load-normals", "0", "--load-depths", "0", "--lang", "en", "--init-ply", str(model), "--out", str(out),
             "--images", "all"]
    print(subprocess.list2cmdline(args))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "render.log", "w", encoding="utf-8") as log:
        r = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
    rec = {"run": str(run), "views": str(views), "model": str(model), "command": args, "exit": r.returncode}
    ot = out / "scene_transform.json"
    if ot.is_file() and not identity(ot):
        rec["warning"] = "the render centred the scene: the faces do not line up with the model"
    (out / "eval_render.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"exit {r.returncode}" + (f"  {rec['warning']}" if "warning" in rec else ""))
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
