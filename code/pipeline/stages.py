"""The stages of a recipe, in order. Each one writes under the run folder and is skipped when its result is there
(--redo <stage> makes it again). The code is the batch tool's (the tool the paper's runs were made with) for the same
steps; the paper's command lines are given in recipes/README.md.

  frames -> masks -> sfm -> geometry -> skypts -> groundpts -> dataset -> pano -> seed -> train

Run folder:
  frames/            cam0/ cam1/ (or the folder given)
  masks/             masks/ masks_sfm/ people_masks/   (masking/, people + selfie stick + lens edge)
  masks_sky/         sky_masks/                        (masking/, sky)
  sfm/sparse/0       spirula sfm auto
  geometry/          normals/ depths/ (+ images, sparse links)   spirula geometry --depth
  points/sky/        the SfM model without the sky points        (filter_sky_points.py)
  points/ground/     the SfM model without the points under the ground (filter_ground_points.py + depthcut)
  points/cast/       the model the depth seed is cast with (C2: sky and ground cuts, as the paper)
  train_dataset/     images masks sky_masks normals depths sparse/0 (hard links; the test views left out)
  sky_pano/          sky_pano.jpg (+ .json up / forward), sky_pano_train.jpg, skybox webp
  seed/seed.ply      SfM points + depth points
  train/             spirula train output (splat.ply)
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .sb import pointedit as pe

HERE = Path(__file__).resolve().parent
SKY = HERE / "sky"
REPO = HERE.parent
IMAGE_EXT = (".jpg", ".jpeg", ".png")


class Run:
    def __init__(self, recipe: dict, out: Path, source: Path, tools: dict, holdout: Path | None, adopt: dict,
                 iterations: int | None = None, log=print):
        self.r, self.out, self.source, self.tools, self.log = recipe, out, source, tools, log
        self.holdout_file = holdout
        self.adopt = {k: Path(v) for k, v in adopt.items()}
        self.iterations = iterations or recipe["train"]["iterations"]
        self.py = tools.get("python") or sys.executable    # the sky tools' Python (numpy, opencv-python)

    # where things are (an adopted part is used where it is)
    def p(self, *a) -> Path:
        return self.out.joinpath(*a)

    @property
    def frames(self) -> Path:
        if "frames" in self.adopt:
            return self.adopt["frames"]
        return self.source if self.source.is_dir() else self.p("frames")

    @property
    def masks(self) -> Path:
        return self.adopt.get("masks", self.p("masks", "masks"))

    @property
    def masks_sfm(self) -> Path:
        return self.adopt.get("masks_sfm", self.p("masks", "masks_sfm"))

    @property
    def sky_masks(self) -> Path:
        return self.adopt.get("sky_masks", self.p("masks_sky", "sky_masks"))

    @property
    def sparse(self) -> Path:
        return self.adopt.get("sfm", self.p("sfm", "sparse", "0"))

    @property
    def geometry(self) -> Path:
        return self.adopt.get("geometry", self.p("geometry"))

    def holdout(self) -> set[str]:
        if not self.holdout_file:
            return set()
        return {s.strip().replace("\\", "/") for s in self.holdout_file.read_text(encoding="utf-8").splitlines()
                if s.strip() and not s.lstrip().startswith("#")}

    def skip_args(self) -> list[str]:
        return ["--skip-images", str(self.holdout_file)] if self.holdout_file else []

    def run(self, args: list, name: str, cwd: Path | None = None) -> None:
        args = [str(a) for a in args]
        logf = self.p("logs", f"{name}.log")
        logf.parent.mkdir(parents=True, exist_ok=True)
        self.log(f"[{name}] " + subprocess.list2cmdline(args))
        with open(logf, "a", encoding="utf-8") as f:
            f.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}\n{subprocess.list2cmdline(args)}\n")
            f.flush()
            rc = subprocess.run(args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            raise RuntimeError(f"{name} failed (exit {rc}), see {logf}")


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT) if folder.is_dir() else 0


def link_tree(src: Path, dst: Path) -> None:
    """dst = the same files as src, by hard links (a copy across drives)."""
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        t = dst / f.relative_to(src)
        if t.exists():
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, t)
        except OSError:
            shutil.copy2(f, t)


def folder_link(target: Path, link: Path) -> None:
    """A folder link (junction on Windows, symlink elsewhere): spirula geometry writes into the dataset's maps."""
    if link.exists() or os.path.islink(link):
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target.resolve()), str(link))
    else:
        os.symlink(target.resolve(), link, target_is_directory=True)


def n_points(points_bin: Path) -> int:
    with open(points_bin, "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


# --- 1. frames ---------------------------------------------------------------------------------

def frames(R: Run) -> None:
    if R.frames.is_dir() and count_images(R.frames):
        R.log(f"[frames] {count_images(R.frames)} frames in {R.frames}")
        return
    f = R.r["frames"]
    R.run([R.tools["spirula"], "sam", "extract", R.source, "-o", R.p("frames"), "--skip", f["skip"], "--sync"], "frames")


# --- 2. masks (masking/, Apache-2.0) ----------------------------------------------------------------

def masks(R: Run) -> None:
    m = R.r["masks"]
    py = R.tools.get("masking_python") or sys.executable
    if "masks" not in R.adopt and not count_images(R.masks):
        R.run([py, "-m", "src.cli", "run", R.frames, "--recursive", "--preset", m["preset"], "--out", R.p("masks")],
              "masks", cwd=REPO / "masking")
    if m.get("sky_preset") and "sky_masks" not in R.adopt and not count_images(R.sky_masks):
        R.run([py, "-m", "src.cli", "run", R.frames, "--recursive", "--preset", m["sky_preset"], "--out",
               R.p("masks_sky")], "masks_sky", cwd=REPO / "masking")


# --- 3. SfM ------------------------------------------------------------------------------------

def sfm(R: Run) -> None:
    if (R.sparse / "points3D.bin").is_file():
        R.log(f"[sfm] {n_points(R.sparse / 'points3D.bin'):,} points in {R.sparse}")
        return
    s = R.r["sfm"]
    args = [R.tools["spirula"], "sfm", "auto", R.frames, "-o", R.p("sfm"), "--data-type", s["data_type"],
            "--quality", s["quality"], "--camera-model", s["camera_model"], "--rig", s["rig"],
            "--sequence", s["sequence"]]
    if count_images(R.masks_sfm):
        args += ["--masks", R.masks_sfm]
    R.run(args, "sfm")


# --- 4. normal and depth maps -------------------------------------------------------------------------

def geometry(R: Run) -> None:
    g = R.geometry
    if count_images(g / "depths") >= count_images(R.frames):
        R.log(f"[geometry] {count_images(g / 'depths')} depth maps in {g}")
        return
    folder_link(R.frames, g / "images")
    folder_link(R.sparse.parent, g / "sparse")
    args = [R.tools["spirula"], "geometry", g, "--depth"]
    if R.r["geometry"].get("model"):
        args += ["--model", R.r["geometry"]["model"]]
    R.run(args, "geometry")


# --- 5. sky points -----------------------------------------------------------------------------------

def skypts(R: Run) -> None:
    out = R.p("points", "sky", "sparse", "0")
    wanted = R.r["sky_points"]["on"] or (R.r["seed"]["on"] and "sky" in R.r["seed"].get("cast_cuts", ()))
    if not wanted or (out / "points3D.bin").is_file():
        return
    R.run([R.py, "-u", SKY / "filter_sky_points.py", R.sparse.parent.parent, "--model",
           os.path.relpath(R.sparse, R.sparse.parent.parent), "-o", out, "--sky-masks", R.sky_masks,
           "--max-sky", R.r["sky_points"]["max_sky"], "--report", R.p("points", "sky", "sky_points.npz"),
           *R.skip_args()], "skypts", cwd=SKY)


# --- 6. points under the ground ----------------------------------------------------------------------

def groundpts(R: Run) -> None:
    g = R.r["ground_points"]
    home = R.p("points", "ground")
    out = home / "sparse" / "0"
    if not g["on"] or (out / "points3D.bin").is_file():
        return
    raw = home / "camera" / "sparse" / "0"          # the camera-height cut; the depth rule below decides
    R.run([R.py, "-u", SKY / "filter_ground_points.py", R.sparse, "-o", raw, "--depth", g["depth"],
           "--reach", g["reach"], "--max-drop", "100", "--report-dir", home], "groundpts", cwd=SKY)
    from .sb import depthcut
    info = json.loads((home / "ground.json").read_text(encoding="utf-8"))
    ids, xyz, _, _ = pe.read_points(R.sparse / "points3D.bin")
    with np.load(home / "ground_points.npz") as z:
        at = dict(zip(z["ids"].tolist(), z["height"].tolist()))
    height = np.array([at.get(int(i), 0.0) for i in ids])
    gone, counts = depthcut.hidden_points(R.sparse, ids, xyz, info["up"], info["H"], height, R.geometry / "depths",
                                          R.geometry / "normals", R.masks, R.sky_masks, test=R.holdout(),
                                          judge=g.get("judge") or {})
    before, after = pe.write_model(R.sparse, out, set(ids[gone].tolist()))
    info.update(method_used="depth", camera_cut=info.get("cut"), cut=before - after, depth_judge=counts)
    (home / "ground.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    R.log(f"[groundpts] {before - after:,} points under the ground removed (camera height alone: {info['camera_cut']:,})")


# --- 7. training dataset ---------------------------------------------------------------------------

def cut_model(R: Run, cuts: list[str], name: str) -> Path:
    """The SfM model without what each cut ('sky', 'ground') dropped, then without the test views' images."""
    ids = pe._ids(R.sparse / "points3D.bin")
    keep = ids
    for c in cuts:
        keep = np.intersect1d(keep, pe._ids(R.p("points", c, "sparse", "0", "points3D.bin")))
    home = R.p("points", name)
    cut = home / "cut" / "sparse" / "0"
    pe.write_model(R.sparse, cut, set(np.setdiff1d(ids, keep).tolist()))
    out = home / "sparse" / "0"
    gone = pe.without_images(cut, out, R.holdout())
    R.log(f"[{name}] model {len(keep):,} points ({' + '.join(cuts) or 'no'} cut), {gone} test views left out")
    return out


def dataset(R: Run) -> None:
    v = R.p("train_dataset")
    if (v / "sparse" / "0" / "points3D.bin").is_file():
        return
    cuts = [c for c, k in (("sky", "sky_points"), ("ground", "ground_points")) if R.r[k]["on"]]
    model = cut_model(R, cuts, "train")
    parts = {"images": R.frames, "masks": R.masks, "normals": R.geometry / "normals", "depths": R.geometry / "depths"}
    if R.r["sky_pano"]["on"]:                   # the trainer reads sky_masks/ when it is there: C1 and C3 only
        parts["sky_masks"] = R.sky_masks
    for k, src in parts.items():
        link_tree(src, v / k)
    link_tree(model, v / "sparse" / "0")
    if R.r["seed"]["on"] and R.r["seed"].get("cast_cuts", cuts) != cuts:
        cut_model(R, R.r["seed"]["cast_cuts"], "cast")


# --- 8. sky panorama -------------------------------------------------------------------------------

def read_poses(images_bin: Path) -> list[np.ndarray]:
    out = []
    with open(images_bin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _id, qw, qx, qy, qz, _tx, _ty, _tz, _cam = struct.unpack("<idddddddi", f.read(64))
            while f.read(1) != b"\0":
                pass
            pts = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * pts, 1)
            out.append(np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]]))
    return out


def pano_basis(images_bin: Path) -> dict:
    """up / forward the way sky_panorama.py lays out its panorama (the trainer reads them from <pano>.json)."""
    ups = np.array([R.T @ np.array([0, -1.0, 0]) for R in read_poses(images_bin)])
    up = ups.mean(0)
    up /= np.linalg.norm(up)
    fwd = np.array([1.0, 0, 0]) - up * up[0]
    if np.linalg.norm(fwd) < 0.1:
        fwd = np.array([0, 1.0, 0]) - up * up[1]
    fwd /= np.linalg.norm(fwd)
    return {"up": up.tolist(), "forward": fwd.tolist(), "agreement": round(float(np.mean(ups @ up)), 4)}


def write_train_pano(d: Path) -> Path:
    """The training background: sky_pano.jpg with only the sky that was seen (above the horizon, not inpainted)
    and everything else, the inpainted part, the forest band and the grey under the horizon, in the seen sky's
    mean colour. A floor left half see-through then shows sky and is pushed to fill in. Needs inpaint_mask.png
    beside the panorama (sky_panorama.py --below inpaint writes it)."""
    from PIL import Image
    pano = np.asarray(Image.open(d / "sky_pano.jpg").convert("RGB"))
    h, w = pano.shape[:2]
    keep = np.zeros((h, w), bool)
    keep[: h // 2] = True                                # the pano is laid out with the horizon at the middle row
    mp = d / "inpaint_mask.png"
    if not mp.is_file():
        raise RuntimeError(f"{mp} is missing: the inpainted sky would be left in the training background")
    keep &= np.asarray(Image.open(mp).convert("L").resize((w, h), Image.NEAREST)) < 128
    out = np.empty_like(pano)
    out[:] = pano[keep].mean(0).round().astype(np.uint8) if keep.any() else pano.reshape(-1, 3).mean(0)
    out[keep] = pano[keep]
    Image.fromarray(out).save(d / "sky_pano_train.jpg", quality=95)
    shutil.copyfile(d / "sky_pano.json", d / "sky_pano_train.json")
    return d / "sky_pano_train.jpg"


def pano(R: Run) -> None:
    s = R.r["sky_pano"]
    d = R.p("sky_pano")
    if not s["on"] or (d / "sky_pano_train.jpg").is_file():
        return
    if not (d / "sky_pano.jpg").is_file():
        args = [R.py, "-u", SKY / "sky_panorama.py", "--images", R.frames, "--masks", R.sky_masks,
                "--model", R.sparse, "--sky-white", "-o", d, "--config", s["config"], *R.skip_args()]
        if R.tools.get("iopaint"):
            args += ["--iopaint", R.tools["iopaint"]]
        R.run(args, "pano", cwd=SKY)
    b = pano_basis(R.sparse / "images.bin")
    (d / "sky_pano.json").write_text(json.dumps(
        {"up": b["up"], "forward": b["forward"], "frame": f"{R.sparse} world",
         "note": "basis by sky_panorama.py's rule, for spirula --sky-pano"}, indent=1), encoding="utf-8")
    write_train_pano(d)
    R.log(f"[pano] {d / 'sky_pano_train.jpg'}")


# --- 9. depth starting points ------------------------------------------------------------------------

def seed(R: Run) -> None:
    s = R.r["seed"]
    out = R.p("seed")
    if not s["on"] or (out / "seed.ply").is_file():
        return
    from . import seed_depth
    cast = R.p("points", "cast", "sparse", "0")
    seed_depth.make(R.p("train_dataset"), out, cast if (cast / "points3D.bin").is_file() else None,
                    {k: v for k, v in s.items() if k in seed_depth.PAPER}, log=R.log, sky_masks=R.sky_masks)


# --- 10. training -----------------------------------------------------------------------------------

def train_args(R: Run) -> list:
    t = R.r["train"]
    n = R.iterations
    args = [R.tools["spirula"], "train", t["preset"], "--data", R.p("train_dataset"), "--output-dir-prefix", R.out,
            "--output-dir-name", "train", "--num-iterations", n, "--cap-max", t["cap_max"],
            "--steps-per-save", t["steps_per_save"], "--save-full-checkpoint", "1", "--save-only-latest-checkpoint", "1",
            "--disable-viewer", "1", "--cache-images", t["cache_images"],
            "--train-resolution-divisor", t["train_resolution_divisor"]]
    if R.r["sky_pano"]["on"]:
        args += ["--sky-pano", R.p("sky_pano", "sky_pano_train.jpg"), "--sky-alpha-weight", t["sky_alpha_weight"],
                 "--sky-erode", t["sky_erode"], "--sky-band", t["sky_band"]]
    args += ["--normal-supervision-weight", t["normal_weight"],
             "--supervision-warmup", int(round(n * t["supervision_warmup_share"])),
             "--depth-supervision-weight", t["depth_weight"]]
    if R.r["seed"]["on"]:
        args += ["--seed-pointcloud", R.p("seed", "seed.ply")]
    return args


def train(R: Run) -> None:
    if list(R.p("train").rglob("splat.ply")):
        R.log(f"[train] done before: {R.p('train')}")
        return
    R.run(train_args(R), "train")
    got = sorted(R.p("train").rglob("splat.ply"), key=lambda p: p.stat().st_mtime)
    R.log(f"[train] {got[-1] if got else 'no splat.ply written'}")


STAGES = {"frames": frames, "masks": masks, "sfm": sfm, "geometry": geometry, "skypts": skypts,
          "groundpts": groundpts, "dataset": dataset, "pano": pano, "seed": seed, "train": train}
