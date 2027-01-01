"""the masking tool without the window: ``python -m src.cli <command> ...`` (for batch pipelines).

``sky``: a sky mask for every image of a folder, at the image's full resolution — the Sky special
Object's model and settings (src/core/special.py), its edge decided again on the full-size image
(src/core/sky_edges.py), as the Export window does with "Sky edges at full resolution".

    python -m src.cli sky scene/images --out scene/sky_masks --recursive

``--color-preset NAME`` then puts By Color on each full-size mask, as the app's auto tool does: a preset saved
in the app's By Color panel (config.local.json) or a .json file of those settings (p109). With it, tree tips the
sky model painted over are taken out by a second By Color with a wider band from the first one's edge (p192;
p110's tree tips rule is gone since p194), and SAM2 brings back the sky pieces whose colors the preset does not
have (p111, src/core/sky_sam2.py): on the GPU (keep it free: no training, no viewer), or ``--cpu`` (about 10x
slower). By Color alone misses those pieces (missed 1.13 % against 0.34 % on the 0022 truth), so there is no
way to leave SAM2 out.

``lens``: a fisheye's image circle for every image — the Lens edge special Object's circle, found in
each camera folder's frames (cam0/ and cam1/ may differ), pulled in by a margin over the lens rim's glow.

    python -m src.cli lens scene/images --out scene/masks --recursive [--and-with scene/person_masks]

``person``: people and what they carry (the selfie stick, a bag) for every image, from SAM3's text
prompts (src/core/people.py) — on the GPU, so never while a training runs.

    python -m src.cli person scene/images --out scene/people_masks --recursive

A scene's ``masks/`` (people and the lens edge, black = ignored): ``person`` to a folder, then ``lens``
``--and-with`` it into ``masks/``.

``fixed``: a selfie stick by vote instead of a "black pole" prompt that also finds street lamps: what masks of
only it cover on the same pixels in most frames of each camera folder (src/core/fixed_mask.py), for ``--and-with``.

    python -m src.cli person scene/images --out tmp/pole --recursive --labels "black pole" --attach ""
    python -m src.cli fixed tmp/pole --out scene/fixed_masks
    python -m src.cli person scene/images --out scene/people_masks --recursive --labels person --and-with scene/fixed_masks

``motion``: after SfM (made with the people masked), the people masks again with the pieces its poses show
standing still (posts, signs SAM3 took for people) let go, every piece's label in the report (src/core/motion.py,
plan dynmask.html D3, p301; CPU, about 1 s a frame).

    python -m src.cli motion scene/images --recursive --people scene/people_masks --sparse scene/sparse/0 --keep scene/masks_sfm --out scene/people_moving

Presets (src/batchmask/): which steps a scene gets and with what settings — above all the SAM3 prompts,
which fit the rig and scenes a preset was checked on and maybe nothing else.

    python -m src.cli run scene/images --preset osmo360-selfie-stick --out scene --recursive
    python -m src.cli probe scene/images --out tmp/probe --recursive --preset people-only --also "black pole;bag"
    python -m src.cli preset list | show NAME | save NAME --from NAME --labels "person;silver pole"

``run`` writes ``masks/`` (``masks_sfm/`` too when the preset's lens has an SfM circle) and ``sky_masks/`` into the scene folder, all of a preset's steps; ``probe`` tries
prompts on a few frames (a table, contact sheets, scores against hand-checked masks) before a whole run;
``sky``, ``lens`` and ``person`` take ``--preset`` too, their own options changing it.

Common to all:

- One PNG per image, named ``<image name>.png`` (``00011.jpg.png``; ``--names stem``: ``00011.png``),
  sub-folders kept (``cam0/``, ``cam1/``).
- Files already in ``--out`` are never replaced unless asked: ``--skip-existing`` (carry on after a
  stop) or ``--overwrite``.
- sky and lens use no GPU (sky: about 2-3 s per 3840² image on the CPU; lens: about 0.1 s). person needs
  about 4.5 GB of it (about 2 s per image) and refuses to start when less is free.
- Exit code 0 when every image got a mask, 1 when some failed (listed), 2 for a wrong call.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.sky_sam2 import SKY_GPU_NEEDED, SKY_SAM2
from src.core.special import LENS_MARGIN  # % of the radius: the soft, dark rim (p127: 2 -> 5, p131: 7)
from src.parts import CHECKPOINTS
from src.version import app_version

ROOT = Path(__file__).resolve().parents[1]
SKY_MODEL = CHECKPOINTS / "sky" / "skyseg.onnx"
LENS_SAMPLES = 16  # frames per camera folder the circle is found in
PERSON_DONE = "--- person done"  # p248, CLI_CONTRACT: run's line once the people's masks (and masks\) are written
TICK = 25  # p303: SAM3's first halves log every this many frames (they write nothing until done)
SKY_WORKERS = 4  # p226: threads making the next frames' sky model and By Color while SAM2 has one
SAM3_MODEL = CHECKPOINTS / "sam3" / "sam3.pt"
SAM2_MODEL = SKY_SAM2  # SAM2 tiny: the engine wants a path; sky after By Color loads it
GPU_NEEDED = 5.0  # GB free before person starts (SAM3 at 1024 px peaked at 4.2 GB on 0022)
ADDED_WARN = 0.01  # person report: union propagation added more than this share of the frame (0022 max 0.0092)
KEYFRAME_MIN_PIECE = 0.0005  # of the frame: smaller pieces of a keyframe's people are not propagated


def _write_png(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise IOError(f"PNG encode failed for {path}")
    buf.tofile(str(path))  # non-ASCII Windows paths


def _read_mask(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    return None if m is None else m > 127


class Batch:
    """A folder's images, where their masks go, which to make, and the run's report."""

    def __init__(self, command: str, images: Path, out: Path, recursive: bool, names: str, existing: str,
                 settings: dict, log: Callable[[str], None] = print):
        from src.engine.imageio import find_images, image_key, key_stem

        paths = find_images(images, recursive=recursive)
        if not paths:
            raise SystemExit(f"No images in {images}" + ("" if recursive else " (sub-folders: --recursive)"))
        self.images, self.out, self.names, self.log = images, out, names, log
        self._stem = key_stem
        self.keys = [image_key(images, p) for p in paths]
        there = [k for k in self.keys if self.target(k).exists()]
        if there and existing == "stop":
            raise SystemExit(f"{len(there)} of {len(self.keys)} mask(s) already in {out} "
                             f"(e.g. {self.target(there[0]).name}). Nothing written. "
                             "--skip-existing to carry on, --overwrite to replace them.")
        skip = set(there) if existing == "skip" else set()
        self.todo = [k for k in self.keys if k not in skip]
        self.report = {
            "command": command, "version": app_version(), "images": str(images), "out": str(out),
            "settings": dict(settings, names=names), "total": len(self.keys),
            "skipped_existing": len(self.keys) - len(self.todo), "written": 0, "failed": [], "frames": {},
        }
        self._t0 = time.time()

    def name(self, key: str) -> str:
        return f"{key}.png" if self.names == "name" else f"{self._stem(key)}.png"

    def target(self, key: str) -> Path:
        return self.out / self.name(key)

    def run(self, make: Callable[..., Tuple[np.ndarray, dict]], what: Callable[[dict], str],
            ahead: Optional[Callable[[str], object]] = None, workers: int = 1) -> dict:
        """*make*(key) -> (the mask to write, what to note for that frame); one bad image never ends it.
        *ahead*(key) (p226): the part of a frame that needs no GPU, made on *workers* threads for the next frames
        while *make*(key, ahead's result) has this one (and writes on them too); the same masks in the same order.
        A frame's seconds are then from when it was its turn."""
        if ahead is None or workers < 1:
            ahead, workers = None, 0
        pool = ThreadPoolExecutor(max(1, workers), thread_name_prefix="ahead") if workers else None
        coming = {}

        def soon(i):
            for k in self.todo[i:i + 2 * workers]:
                if k not in coming:
                    coming[k] = pool.submit(ahead, k)

        writing = []
        try:
            for n, key in enumerate(self.todo, 1):
                t = time.time()
                try:
                    if pool:
                        soon(n - 1)
                        mask, note = make(key, coming.pop(key).result())
                        writing.append((key, pool.submit(_write_png, self.target(key), mask)))
                    else:
                        mask, note = make(key)
                        _write_png(self.target(key), mask)
                except Exception as e:
                    self.fail(key, f"{type(e).__name__}: {e}", f"[{n}/{len(self.todo)}]")
                    continue
                self.report["written"] += 1
                self.report["frames"][key] = dict(note, seconds=round(time.time() - t, 2))
                self.log(f"[{n}/{len(self.todo)}] {key}  {what(note)}  {time.time() - t:.1f}s")
        finally:
            if pool:
                for f in coming.values():
                    f.cancel()
                pool.shutdown(wait=True)
        for key, f in writing:  # a write that failed: the frame is not written after all
            if f.exception() is not None:
                self.report["written"] -= 1
                self.report["frames"].pop(key, None)
                self.fail(key, f"{type(f.exception()).__name__}: {f.exception()}")
        self.report["seconds"] = round(time.time() - self._t0, 1)
        return self.report

    def fail(self, key: str, error: str, where: str = "") -> None:
        self.report["failed"].append({"image": key, "error": error})
        self.log(f"{where} {key}  FAILED: {error}".strip())


def sky_folder(*args, **kw) -> dict:
    """The ``sky`` command (:func:`sky_steps` run through)."""
    g = sky_steps(*args, **kw)
    next(g)
    return _resume(g)


def sky_steps(images: Path, out: Path, recursive: bool = False, names: str = "name", invert: bool = False,
               threshold: float = 50.0, grow: int = 0, top_only: bool = False, refine: bool = True,
               edges: bool = True, max_side: int = 1024, model_path: Path = SKY_MODEL,
               existing: str = "stop", log=print, color: Optional[dict] = None, tree_tips: bool = False,
               device: str = "cuda", auto_blue: bool = True, auto_rules: bool = True,
               remove_labels: Sequence[str] = (), remove_threshold: float = 0.4,
               sam3_model: Path = SAM3_MODEL, sam3_sky: int = 0, sam3_sky_threshold: float = 0.3,
               floaters: bool = True, outside_trees: int = 0, wires: int = 0, workers: int = SKY_WORKERS,
               models=None, model_input: int = 640) -> dict:
    """The ``sky`` command; returns its report (also what ``--report`` writes). *color*: By Color settings (a
    preset as the app saves it, see :func:`color_preset`) put on each full-size mask before ``invert``;
    *tree_tips*: not used (p110's rule is gone since p194: By Color's second pass does its work; kept for the
    presets and callers that still pass it).
    *auto_rules* (the default): with them, By Color's brightness range and colors picked from this dataset's
    frames instead of the preset's (:func:`src.core.sky_auto.auto_color`): a preset is picked in one scene, the rules
    fit any. Without, *auto_blue*: the preset's colors, this dataset's saturated sky blues added first
    (:func:`src.core.sky_blue.pick_blues`, from a few frames' sure sky). With
    *color*, SAM2 on *device* then brings back the sky pieces By Color left out
    (:func:`src.core.sky_sam2.sam2_tiles`). *remove_labels* (an optional last step, p167): what SAM3 finds for them
    (buildings, walls, water: where By Color's bright and blue-gray colors spill) is taken out of the sky.
    *sam3_sky* > 0 (an optional step, p177): what SAM3 finds for "sky", shrunk by that many px at full size, added
    to the sky, as SAM2 adds (sure sky only: SAM3's edge is coarse, the shrink leaves it out); before
    *remove_labels*, which still wins. 32 on 0022: missed 0.91 -> 0.80 %, spill 1.00 -> 1.01 %.
    *floaters* (with *color*, p181): small bluish not-sky islands far out in open sky filled
    (:func:`src.core.refine.sky_floaters`), after the SAM3 sky and before *remove_labels*.
    *outside_trees* > 0 (an optional step, p192): sky pieces over that many px from the main sky and outside what
    SAM3 finds for trees taken out (:func:`src.core.refine.far_outside_trees`: white flowers on the ground), after
    the floaters. *wires* > 0 (p249): thin dark power lines in the sky taken out, grown that many px
    (:func:`src.core.refine.sky_wires`), last but *remove_labels*. *models* as in :func:`person_folder` (SAM3, SAM2
    and the sky model kept). *model_input* (p304): the side the sky model sees the working image at.

    A generator in two halves (p248, as :func:`person_steps`): SAM3 on every frame to make (what the recipe asks it:
    :meth:`SkyMaker.sam3_groups`), kept at the working size, a yield, then the rest (By Color's rules, the sky model,
    SAM2, the CPU steps; no SAM3 there). ``run`` puts the people between the two."""
    from src.core.sky_recipe import SkyMaker, recipe, sam3_work
    from src.engine.imageio import read_rgb, resize_mask

    if tree_tips:
        log("tree tips: the rule is gone since p194 (By Color twice does its work), ignored")
    r = recipe(threshold=threshold, grow=grow, top_only=top_only, refine=refine, edges=edges, max_side=max_side,
               color=color, auto_blue=auto_blue, auto_rules=auto_rules, remove_labels=remove_labels,
               remove_threshold=remove_threshold, sam3_sky=sam3_sky, sam3_sky_threshold=sam3_sky_threshold,
               floaters=floaters, outside_trees=outside_trees, wires=wires, model_input=model_input)
    own = models is None
    if own:
        models = _models(device, sam3_model, log)
    try:
        settings = {}
        b = Batch("sky", images, out, recursive, names, existing, log=log, settings=settings)
        maker = SkyMaker(r, model_path, sam3_model, device, engine=lambda _m, _d: models.sam3(),
                         sam2_engine=lambda _d: models.sam2(), sam2_model=SAM2_MODEL, log=log,
                         model=lambda: models.sky(model_path))
        b.report["settings"] = settings = dict(maker.settings(), invert=invert, names=names)
        groups = maker.sam3_groups()
        found = {}  # key -> (working shape, SAM3's masks packed): about 64 KB a mask at 1024 px
        if groups and b.todo:
            t = time.time()
            eng = models.sam3()
            for n, key in enumerate(b.todo, 1):
                _tick(log, "SAM3 sky", n, len(b.todo), t)
                try:
                    masks = sam3_work(eng, read_rgb(images / key), groups, r.max_side)
                except Exception:  # left to the second half, where it fails as before (Batch notes it)
                    continue
                found[key] = (masks[0].shape, [np.packbits(m) for m in masks])
            log(f"SAM3 on {len(found)} frame(s) for the sky in {time.time() - t:.0f} s (the rest after)")
        yield
        maker.prepare(images, b.keys, settings, load=bool(b.todo) and not found)
        if found and maker.color is not None:
            maker.use(models.sam2())  # SAM2 alone now, SAM3's part is done

        def ahead(key):  # p226: reading, the model and By Color on *workers* threads ahead of SAM2
            rgb = read_rgb(images / key)
            return rgb, maker.first(rgb)

        def make(key, pre=None):
            rgb, first = pre if pre is not None else (read_rgb(images / key), None)
            got = found.pop(key, None)
            if got is not None:
                shape, packed = got
                got = [resize_mask(np.unpackbits(p, count=shape[0] * shape[1]).reshape(shape).astype(bool),
                                   rgb.shape[:2]) for p in packed]
            elif groups:
                maker.use(models.sam3())  # a frame the first half could not do (SAM2 loads on it again)
            full, note = maker.make(rgb, first=first, found=got)
            return (~full if invert else full), note

        return b.run(make, lambda note: f"sky {100 * note['sky']:.1f}%", ahead, workers)
    finally:
        if own:
            models.close()


def _folder(key: str) -> str:
    return key.rsplit("/", 1)[0] if "/" in key else ""


def find_circles(images: Path, keys: Sequence[str], samples: int = LENS_SAMPLES,
                 max_side: int = 1024) -> Dict[str, Optional[dict]]:
    """The image circle (radius, cx, cy in % of the inscribed circle, as the Lens edge Object keeps them) of
    each camera folder among *keys*, from up to *samples* frames spread over it; with how much single
    frames disagree (``spread``: their standard deviation). None for a folder with no circle to see."""
    from src.core.special import detect_lens_circle
    from src.engine.imageio import read_rgb, to_working

    groups: Dict[str, List[str]] = {}
    for k in keys:
        groups.setdefault(_folder(k), []).append(k)
    found: Dict[str, Optional[dict]] = {}
    for folder, ks in groups.items():
        pick = [ks[i] for i in np.unique(np.linspace(0, len(ks) - 1, min(samples, len(ks))).astype(int))]
        frames = [to_working(read_rgb(images / k), max_side) for k in pick]
        circle = detect_lens_circle(frames)
        if circle is not None:
            singles = [c for c in (detect_lens_circle([f]) for f in frames) if c is not None]
            if len(singles) > 1:
                circle["spread"] = {p: round(float(np.std([c[p] for c in singles])), 2) for p in ("radius", "cx", "cy")}
            circle["frames"] = len(pick)
        found[folder] = circle
    return found


def lens_folder(images: Path, out: Path, recursive: bool = False, names: str = "name", invert: bool = False,
                margin: float = LENS_MARGIN, circle: Optional[dict] = None, samples: int = LENS_SAMPLES,
                and_with=None, existing: str = "stop", log=print) -> dict:
    """The ``lens`` command: white = inside the image circle (what training uses), black = outside it and
    the rim's *margin* (% of the radius). *circle*: radius / cx / cy (%) for every folder instead of
    finding it. *and_with*: a mask folder (white = keep, same names), or a list of them (``run``'s layers),
    multiplied in, e.g. people already masked: the result is one ``masks/`` folder. Returns the report."""
    from src.core.special import LENS_EDGE, Special, lens_circle, lens_edge_mask
    from src.engine.imageio import original_size

    withs = [] if and_with is None else list(and_with) if isinstance(and_with, (list, tuple)) else [and_with]
    b = Batch("lens", images, out, recursive, names, existing, log=log, settings={
        "margin": margin, "given_circle": circle, "samples": samples, "invert": invert,
        "and_with": (str(withs[0]) if len(withs) == 1 else [str(p) for p in withs]) if withs else None})
    if circle is not None:
        circles = {f: dict(circle) for f in {_folder(k) for k in b.todo}}
    else:
        circles = find_circles(images, b.todo, samples)
    b.report["circles"] = {}
    for folder, c in circles.items():
        name = folder or "."
        if c is None:
            log(f"{name}: no image circle found (no black edge around the images: not a fisheye?)")
        else:
            b.report["circles"][name] = c
            log(f"{name}: circle radius {c['radius']} %, center {c['cx']:+} / {c['cy']:+} %"
                + (f" (from {c['frames']} frame(s); single frames differ by ±{c['spread']['radius']} / "
                   f"±{c['spread']['cx']} / ±{c['spread']['cy']})" if "spread" in c else ""))
    masks: Dict[Tuple[str, int, int], Tuple[np.ndarray, list]] = {}  # one per camera folder and image size
    missing = []

    def make(key):
        c = circles.get(_folder(key))
        if c is None:
            raise ValueError("no image circle in this folder (pass --radius to set one)")
        h, w = original_size(images / key)
        cache = (_folder(key), h, w)
        if cache not in masks:
            sp = Special.new(LENS_EDGE).with_params(radius=c["radius"] * (1 - margin / 100.0), cx=c["cx"], cy=c["cy"])
            masks[cache] = ~lens_edge_mask(h, w, sp), [round(v, 1) for v in lens_circle(h, w, sp)]
        keep, circle_px = masks[cache]
        for folder in withs:
            keep = _multiply(keep, folder, b.name(key), missing, key)
        return (~keep if invert else keep), {"kept": round(float(keep.mean()), 4), "circle_px": circle_px}

    report = b.run(make, lambda note: f"kept {100 * note['kept']:.1f}%")
    if withs:
        report["and_with_missing"] = missing
        if missing:
            log(f"{len(missing)} mask(s) missing in {', '.join(str(p) for p in withs)}: the lens edge alone was "
                "written there")
    return report


def _multiply(keep: np.ndarray, folder: Path, name: str, missing: List[str], key: str) -> np.ndarray:
    """*keep* times the mask *name* in *folder* (white = keep); noted in *missing* when there is none."""
    other = _read_mask(folder / name) if (folder / name).exists() else None
    if other is None:
        missing.append(key)
        return keep
    if other.shape != keep.shape:
        other = cv2.resize(other.astype(np.uint8), (keep.shape[1], keep.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return keep & other


def fixed_folder(masks: Path, out: Path, share: float, grow: int = 0, white: bool = False,
                 existing: str = "stop", log=print) -> dict:
    """The ``fixed`` command: what *masks* (one thing, e.g. only "black pole": black = it, *white*: white = it)
    covers on the same pixels in at least *share* % of each camera folder's frames
    (src/core/fixed_mask.py), written for every one of those frames under the same name (white = keep,
    black = the fixed mask), to multiply into the others with ``--and-with``. *existing*: stop, skip (only the
    frames with no mask in *out* yet) or overwrite. Returns the report."""
    from src.core.fixed_mask import camera_of, vote

    names = sorted(p.relative_to(masks).as_posix() for p in masks.rglob("*.png"))
    if not names:
        raise SystemExit(f"No PNG masks in {masks}")
    there = {n for n in names if (out / n).exists()}
    if there and existing == "stop":
        raise SystemExit(f"{len(there)} mask(s) already in {out} (e.g. {min(there)}). Nothing written. --overwrite "
                         "to replace them.")
    skip = there if existing == "skip" else set()
    t = time.time()
    report = {"command": "fixed", "version": app_version(), "masks": str(masks), "out": str(out),
              "settings": {"share": share, "grow": grow, "white": white}, "cameras": {}, "written": 0,
              "skipped_existing": 0, "failed": []}
    for cam in sorted({camera_of(n) for n in names}):
        mine = [n for n in names if camera_of(n) == cam]
        read = (_read_mask(masks / n) for n in mine)
        fixed = vote((m if m is None or white else ~m for m in read), share, grow)
        for n in mine:
            if n not in skip:
                _write_png(out / n, ~fixed)
        report["written"] += sum(n not in skip for n in mine)
        report["cameras"][cam or "."] = {"frames": len(mine), "fixed_pct": round(100 * float(fixed.mean()), 2)}
        log(f"{cam or '.'}: {len(mine)} frame(s), fixed mask {100 * fixed.mean():.2f} % of the frame")
    report["skipped_existing"] = len(skip)
    report["seconds"] = round(time.time() - t, 1)
    return report


def _fixed_picture(path: Path, size: Tuple[int, int], grow: int) -> np.ndarray:
    """p302: a fixed mask template (black = masked) at the frame's *size* (h, w), nearest, grown *grow* px."""
    from src.core.refine import grow_mask
    from src.engine.imageio import resize_mask

    m = _read_mask(path) if path.is_file() else None
    if m is None:
        raise SystemExit(f"fixed_image {path}: not found or not an image")
    (ph, pw), (h, w) = m.shape, size
    if abs(ph * w - pw * h) > 0.01 * pw * h:
        raise SystemExit(f"fixed_image {path}: {pw}x{ph}, the frames are {w}x{h} (another aspect ratio)")
    return grow_mask(resize_mask(~m, size), int(grow))


def fixed_layer(images: Path, out: Path, pole: Optional[Path] = None, share: float = 60.0, grow: int = 0,
                bottom: float = 0.0, recursive: bool = False, names: str = "name", existing: str = "stop",
                log=print, pictures: Optional[Dict[str, str]] = None) -> dict:
    """``run``'s fixed layer (p243): what stays in the same place in every frame, from values, no SAM: the vote
    over *pole*'s masks (black = it) of each camera folder (src/core/fixed_mask.py), the bottom *bottom* % of
    the height (a 360 panorama's nadir) and (p302) *pictures*' template of the camera folder ("." = none).
    White = keep, one mask a frame. Returns the report."""
    from src.core.fixed_mask import camera_of, vote
    from src.engine.imageio import original_size

    b = Batch("fixed", images, out, recursive, names, existing, log=log, settings={
        "pole": str(pole) if pole else None, "share": share, "grow": grow, "bottom": bottom,
        "pictures": dict(pictures or {})})
    cams: Dict[Tuple[str, int, int], np.ndarray] = {}

    def make(key):
        h, w = original_size(images / key)
        c = (camera_of(key), h, w)
        if c not in cams:
            fixed = np.zeros((h, w), bool)
            if pole is not None:  # the frames SAM3 ran on (keyframes alone without union)
                there = [pole / b.name(k) for k in b.keys if camera_of(k) == c[0] and (pole / b.name(k)).exists()]
                fixed |= vote((None if m is None else ~m for m in map(_read_mask, there)), share, grow, (h, w))
            pic = (pictures or {}).get(c[0] or ".")
            if pic:
                fixed |= _fixed_picture(Path(pic), (h, w), grow)
            if bottom > 0:
                fixed[int(round(h * (1 - bottom / 100))):] = True
            cams[c] = ~fixed
            log(f"{c[0] or '.'}: fixed mask {100 * fixed.mean():.2f} % of the frame")
        keep = cams[c]
        return keep, {"fixed": round(1 - float(keep.mean()), 4)}

    report = b.run(make, lambda note: f"fixed {100 * note['fixed']:.1f}%")
    report["cameras"] = {(cam or "."): {"frames": sum(camera_of(k) == cam for k in b.keys),
                                        "fixed_pct": round(100 * (1 - float(keep.mean())), 2)}
                         for (cam, _h, _w), keep in cams.items()}
    return report


def compose_folder(images: Path, out: Path, layers: Sequence[Path], recursive: bool = False, names: str = "name",
                   existing: str = "stop", log=print) -> dict:
    """``run``'s ``masks/`` when there is no lens step to do it (p243): the *layers* (white = keep, same names)
    multiplied, no SAM. Returns the report."""
    from src.engine.imageio import original_size

    b = Batch("compose", images, out, recursive, names, existing, log=log,
              settings={"layers": [str(p) for p in layers]})
    missing: List[str] = []

    def make(key):
        keep = np.ones(original_size(images / key), bool)
        for layer in layers:
            keep = _multiply(keep, layer, b.name(key), missing, key)
        return keep, {"kept": round(float(keep.mean()), 4)}

    report = b.run(make, lambda note: f"kept {100 * note['kept']:.1f}%")
    report["layers_missing"] = missing
    return report


def motion_folder(images: Path, out: Path, people: Path, sparse: Path, keep: Optional[Path] = None,
                  recursive: bool = False, names: str = "name", invert: bool = False, existing: str = "stop",
                  judge_all: bool = False, log=print) -> dict:
    """The ``motion`` command (plan dynmask.html D3): *people*'s masks (black = people, same names) with the pieces
    that surely stand still (posts, signs SAM3 took for people) let go, from the SfM model *sparse* (cameras.bin,
    images.bin, points3D.bin) made with the people masked (src/core/motion.py). *keep*: the SfM lens masks (white =
    used), where the background is taken. A frame without a pose, or whose only pieces are the photographer
    (unless *judge_all*), keeps its mask as it is. CPU only. Returns the report (every piece's label)."""
    from src.core.colmap import read_cameras_full
    from src.core.motion import Judge, is_photographer, pieces, read_poses, read_xyz

    for f in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (sparse / f).is_file():
            raise SystemExit(f"No {f} in {sparse} (motion reads a binary COLMAP model)")
    b = Batch("motion", images, out, recursive, names, existing, log=log, settings={
        "people": str(people), "sparse": str(sparse), "keep": str(keep) if keep else None, "invert": invert,
        "judge_all": judge_all})
    poses, seen = read_poses(sparse / "images.bin")

    def grey(key):
        data = np.fromfile(str(images / key), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
        if img is None:
            raise ValueError(f"Could not read image: {images / key}")
        return img

    def person(key):
        m = _read_mask(people / b.name(key)) if (people / b.name(key)).exists() else None
        if m is None:
            raise ValueError(f"no people mask {b.name(key)} in {people}")
        return ~m

    def lens(key):
        return _read_mask(keep / b.name(key)) if keep is not None and (keep / b.name(key)).exists() else None

    judge = Judge(read_cameras_full(sparse), poses, seen, read_xyz(sparse / "points3D.bin"), b.keys, grey, person,
                  lens)
    b.report["no_pose"] = [k for k in b.keys if k not in poses]
    if b.report["no_pose"]:
        log(f"{len(b.report['no_pose'])} image(s) not in the SfM model: their masks are copied as they are")

    def make(key):
        mask = person(key)
        lab, info = pieces(mask)
        if key not in poses:
            comps = [dict(piece=c, share=round(s, 5), bbox=bb, label="no_pose") for c, (s, bb) in info.items()]
        elif not judge_all and all(is_photographer(s, bb, mask.shape[0], max(mask.shape) / 3840)
                                   for s, bb in info.values()):
            comps = [dict(piece=c, share=round(s, 5), bbox=bb, label="photographer") for c, (s, bb) in info.items()]
        else:
            comps = judge.frame(key)
        free = [c["piece"] for c in comps if c["label"] == "static"]
        people_left = mask & ~np.isin(lab, free)
        counts: Dict[str, int] = {}
        for c in comps:
            counts[c["label"]] = counts.get(c["label"], 0) + 1
        note = {"pieces": counts, "freed": round(float((mask & ~people_left).mean()), 5), "components": comps}
        return (people_left if invert else ~people_left), note

    report = b.run(make, lambda note: " ".join(f"{k} {v}" for k, v in sorted(note["pieces"].items())) or "no people")
    total: Dict[str, int] = {}
    for note in report["frames"].values():
        for k, v in note["pieces"].items():
            total[k] = total.get(k, 0) + v
    report["pieces"] = total
    log("pieces: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))
    return report


def gpu_free_gb() -> Optional[float]:
    """Free GPU memory in GB, None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info()
    return free / 2**30


def _sam2_engine(device: str):
    """SAM2 alone (sky after By Color)."""
    from src.engine.inference import InferenceEngine

    eng = InferenceEngine(str(SAM2_MODEL), None, device=device)
    eng.load_sam2()
    return eng


def _engine(model: Path, device: str):
    from src.engine.inference import InferenceEngine

    eng = InferenceEngine(str(SAM2_MODEL), str(model), device=device)
    eng.load_sam3()
    return eng


def _video_predictor(device: str):
    from src.engine.video import video_predictor

    return video_predictor(str(SAM2_MODEL), device)


def _models(device: str, sam3_model: Path = SAM3_MODEL, log=print):
    """The model store of a batch (p247, src/engine/models.py): the loaders above, looked up when called (so a
    test's fakes are used); on the GPU, what is let go to make room reads the free memory."""
    from src.engine.models import Models

    return Models(sam3=lambda: _engine(sam3_model, device), sam2=lambda: _sam2_engine(device),
                  video=lambda: _video_predictor(device),
                  free_gb=(lambda: gpu_free_gb()) if device == "cuda" else (lambda: None), log=log)


def keyframe_indices(n: int, every: int) -> List[int]:
    """The frames SAM3 looks at among *n* in a row: every *every*-th from the first, and the last."""
    picks = list(range(0, n, max(1, every)))
    if picks[-1] != n - 1:
        picks.append(n - 1)
    return picks


def mask_pieces(mask: np.ndarray, min_share: float = KEYFRAME_MIN_PIECE) -> Dict[int, np.ndarray]:
    """A mask's separate pieces as SAM2 objects 1, 2, ..., specks under *min_share* of the frame left out."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    out: Dict[int, np.ndarray] = {}
    for i in range(1, n):
        piece = lab == i
        if piece.sum() >= min_share * mask.size:
            out[len(out) + 1] = piece
    return out


def propagated(images: Path, keys: Sequence[str], marks: Dict[int, np.ndarray], wanted: Callable[[int], bool],
               max_side: int, device: str, propagate, drift: Optional[Dict[int, dict]] = None
               ) -> Iterator[Tuple[int, np.ndarray, int]]:
    """The people of each frame of one camera folder (*keys*, in order) at the working size, in order: the
    keyframes' own masks (*marks*: index -> mask), a frame between two keyframes the union of what SAM2
    carries forward from the one before and back from the one after. Yields (index, mask, the keyframes it
    came from as ``(keyframe index, "fwd" | "back")``; empty for a keyframe; the lowest SAM2 object score of
    the pieces carried into it that are still there, or None: p157, p160). A keyframe's SAM2 run is left out when no frame it reaches is
    *wanted*.

    *drift* (P5, p186): filled per keyframe with how well SAM2 carried the people over from the keyframe before
    it, against SAM3's own mask there: ``{"from": that keyframe's index, "fwd": IoU of what came forward into
    this one, "back": IoU of what this one carried back into it}`` (None when both are empty). Each is in by the
    time this keyframe is handed out."""
    from src.core.propagation import Direction, PropagationPlan

    paths = [images / k for k in keys]
    picks = sorted(marks)
    got: Dict[int, np.ndarray] = {}
    hits: Dict[int, List[Tuple[int, str]]] = {}
    low: Dict[int, float] = {}  # the lowest object score carried into a frame
    nxt = 0  # the next index to hand out
    for j, k in enumerate(picks):
        lo = picks[j - 1] if j else k
        hi = picks[j + 1] if j + 1 < len(picks) else k
        layers = marks[k] if marks[k].ndim == 3 else marks[k][None]  # (layer, h, w): --split keeps two
        seeds: Dict[int, np.ndarray] = {}
        layer_of: Dict[int, int] = {}
        for n, layer in enumerate(layers):
            for piece in mask_pieces(layer).values():
                seeds[len(seeds) + 1] = piece
                layer_of[len(seeds)] = n
        if seeds and any(wanted(i) for i in range(lo + 1, hi) if i not in marks):
            plan = PropagationPlan(lo, hi, k, Direction.BOTH)
            scores: Dict[int, Dict[int, float]] = {}
            for idx, objs in propagate(str(SAM2_MODEL), paths, plan, seeds, max_side, device=device, scores=scores):
                if idx in marks:
                    if drift is not None and idx != k:  # a neighbour keyframe: SAM2's carry against SAM3 there
                        carried = np.zeros(marks[idx].shape[-2:], bool)
                        for o in objs.values():
                            if o.shape == carried.shape:
                                carried |= o
                        own = marks[idx] if marks[idx].ndim == 2 else marks[idx].any(axis=0)
                        uni = int((carried | own).sum())
                        iou = round(int((carried & own).sum()) / uni, 3) if uni else None
                        d = drift.setdefault(max(idx, k), {"from": min(idx, k)})
                        d["fwd" if idx > k else "back"] = iou
                    continue
                kept = [v for o, v in scores.get(idx, {}).items() if o in objs and objs[o].any()]
                if kept:  # a piece SAM2 let go of (empty, score 0.5 or below) has left the view: not a doubt (p160)
                    low[idx] = min(low.get(idx, 1.0), min(kept))
                m = got.get(idx)
                if m is None:
                    m = np.zeros_like(layers)
                for obj, o in objs.items():
                    if o.shape == m.shape[1:]:
                        m[layer_of.get(obj, 0)] |= o
                got[idx] = m
                hits.setdefault(idx, []).append((k, "fwd" if k < idx else "back"))
        while nxt <= k:  # every frame up to this keyframe has had both its keyframes now
            if nxt in marks:
                yield nxt, marks[nxt], [], None
            else:
                m = got.pop(nxt, None)
                if m is None:
                    m = np.zeros_like(layers)
                yield nxt, (m if marks[k].ndim == 3 else m[0]), hits.pop(nxt, []), low.pop(nxt, None)
            nxt += 1


def person_folder(*args, **kw) -> dict:
    """The ``person`` command (:func:`person_steps` run through)."""
    g = person_steps(*args, **kw)
    next(g)
    return _resume(g)


def _tick(log, what: str, n: int, total: int, t: float, every: int = TICK) -> None:
    """p303: a progress line in a loop that writes nothing yet (SAM3's first halves): before frame 1, then every
    *every*-th, ``SAM3 sky 50/1025  412 s`` (frames started so far: the n-th is about to run)."""
    if n == 1 or n % every == 0:
        log(f"{what} {n}/{total}  {time.time() - t:.0f} s")
        sys.stdout.flush()


def _resume(g) -> dict:
    """The rest of a two-half step (p247) after its ``yield``: its report."""
    try:
        next(g)
    except StopIteration as e:
        return e.value
    raise RuntimeError("a step yielded twice")


def person_steps(images: Path, out: Path, recursive: bool = False, names: str = "name", invert: bool = False,
                  labels: Sequence[str] = (), attach: Sequence[str] = (), threshold: float = 0.4,
                  grow: int = 2, max_side: int = 1024, touch: int = 16, model: Path = SAM3_MODEL, device: str = "cuda",
                  and_with: Optional[Path] = None, existing: str = "stop", keyframes: int = 0, propagate=None,
                  split: Optional[Path] = None, hands: Sequence[str] = (), union: bool = False,
                  pole: Sequence[str] = (), pole_out: Optional[Path] = None, bottom: float = 0.0,
                  cars: Sequence[str] = (), cars_out: Optional[Path] = None, nadir: float = 0.0, seam: float = 0.0, nadir_fov: float = 150.0,
                  stick: Sequence[str] = (), models=None, log=print) -> dict:
    """The ``person`` command: black = people and what they carry (ignored in training), white = the rest
    (``--invert``: white = people). Returns the report.

    *keyframes* N > 1: SAM3 only on every N-th frame of each camera folder (and its last), then SAM2
    propagation as the app's (:func:`src.engine.video.propagate`, or *propagate*) from each keyframe to its
    neighbours; a frame in between gets the union of both sides.

    *models* (p247): the batch's :class:`src.engine.models.Models` (SAM3 and the SAM2 video model kept for the next
    step or dataset); None = one of its own, let go at the end (*model*, *device*).

    A generator in two halves (p247): it yields once when SAM3 is done (the keyframes found, or every frame
    without keyframes), the SAM2 propagation and the writing after it, then returns the report. ``run`` runs
    every dataset's first half before any second half, so SAM3 and the SAM2 video model load once each.

    *split*: only the photographer (the pole, who touches it, their bag, *hands* on the pole or the lens rim:
    :func:`src.core.people.split_people`) goes to *out*; everyone else to *split*, same names and colours.
    With keyframes the two are propagated apart.

    *union* (with *keyframes*): SAM3 on every frame as without keyframes, and what SAM2 carries from the
    keyframes added on top: a frame SAM3 alone misses something in (a pole hidden by a hand) gets it from its
    neighbours. As slow as SAM3 on every frame plus the propagation; masks only grow.

    *pole* with *pole_out* (p240, ``run``'s fixed mask): these prompts asked in the same SAM3 call, written alone
    to *pole_out* (black = it, frames SAM3 ran on) and left out of the people. *cars* with *cars_out* (p244, the
    car layer) the same way, grown by *grow*.

    *bottom* (p242): this % of the image height at the bottom masked too (a 360 panorama's nadir).

    *nadir* (p245, 2:1 panoramas only): in the bottom *nadir* % the people are looked for again in the frame seen
    straight down (src/core/nadir.py: SAM3 a second time a frame), where the stretched hand and arm look like a
    person; only what is found there is masked, the ground beside it kept. *nadir_fov* (p288, p291): the down
    view's degrees (an equidistant fisheye, p287), 60-180, clamped with a line in the log; it sees nadir_fov / 3.6 %
    up (41.7 at 150), *nadir* past that = the whole view.

    *seam* (p286, 2:1 panoramas only; p292: this share of the width, 0.25 a quarter, 0 off, at most 1): SAM3 asked
    with the panorama's left *seam* of the width copied after its right edge
    (nadir.seam_pad / seam_fold), so a person crossing the left / right seam is one piece. Off by default: SAM3
    mostly finds both halves anyway.

    *stick*: prompts for the selfie stick (e.g. "black pole"), masked as *labels* but only the pieces reaching the
    bottom centre of the frame (src.core.people.from_bottom): the stick at any angle, not the posts and lamps the
    same words find. A picture of the stick (``fixed_image``) covers only the angle it was drawn at. Not asked on
    2:1 panoramas: the stitching leaves no stick (the grip in the hand comes with the person), and "black pole"
    finds wires and lamps there."""
    from src.core.nadir import FOV_RANGE, band_from_view, down_view, is_panorama, seam_fold, seam_pad, view_band
    from src.core.people import grow_mask, keep_sticks, people_mask, split_people
    from src.engine.imageio import read_rgb, resize_mask, to_working

    every = keyframes if keyframes > 1 else 0
    if seam > 1:  # p292: clamped, not refused
        log(f"seam {seam:g} -> 1 (at most the whole width)")
        seam = 1.0
    if nadir > 0:  # p290: clamped, not refused; p291: nadir past the view = the whole view, no line
        fov = min(max(nadir_fov, FOV_RANGE[0]), FOV_RANGE[1])
        if fov != nadir_fov:
            log(f"nadir_fov {nadir_fov:g} -> {fov:g} degrees (60 to 180)")
        nadir_fov, nadir = fov, min(nadir, view_band(fov))
    b = Batch("person", images, out, recursive, names, existing, log=log, settings={
        "labels": list(labels), **({"stick": list(stick)} if stick else {}), "attach": list(attach), "threshold": threshold, "touch": touch, "grow": grow,
        "max_side": max_side, "invert": invert, "model": str(model), "device": device,
        "and_with": str(and_with) if and_with else None,
        **({"keyframes": every, "propagation_model": SAM2_MODEL.name} if every else {}),
        **({"union": True} if every and union else {}),
        **({"bottom": bottom} if bottom > 0 else {}),
        **({"nadir": nadir, "nadir_fov": nadir_fov} if nadir > 0 else {}),
        **({"seam": seam} if seam > 0 else {}),
        **({"split": str(split), "hands": list(hands)} if split is not None else {})})
    missing: List[str] = []
    if split is not None:
        there = [k for k in b.todo if (split / b.name(k)).exists()]
        if there and existing == "stop":
            raise SystemExit(f"{len(there)} mask(s) already in {split} (e.g. {b.name(there[0])}). Nothing written. "
                             "--skip-existing to carry on, --overwrite to replace them.")
    own = models is None
    if own:
        models = _models(device, model, log)
    eng = models.sam3() if b.todo else None

    masked = list(labels) + [t for t in stick if t not in labels]

    def detect(key):
        """(full size, the people at the working size before growing, what was found)."""
        rgb = read_rgb(images / key)
        work = to_working(rgb, max_side)
        sticks = [] if is_panorama(work.shape) else list(stick)  # a 2:1 panorama stitches the stick away
        asked = list(labels) + sticks + list(attach) + (list(hands) if split is not None else []) + list(pole) + list(cars)
        if seam > 0 and is_panorama(work.shape):
            dets = seam_fold(eng.detect_many(seam_pad(work, seam), list(dict.fromkeys(asked))), work.shape[1])
        else:
            dets = eng.detect_many(work, list(dict.fromkeys(asked)))
        dets = keep_sticks(dets, stick)
        for prompts, folder, g in ((pole, pole_out, 0), (cars, cars_out, grow)):
            if folder is not None:
                target = folder / b.name(key)
                target.parent.mkdir(parents=True, exist_ok=True)
                found = grow_mask(people_mask(dets, work.shape[:2], prompts, (), threshold, touch, 0), g)
                _write_png(target, ~resize_mask(found, rgb.shape[:2]))
        counts: Dict[str, int] = {}
        for d in dets:
            if d.score >= threshold:
                counts[d.label] = counts.get(d.label, 0) + 1
        low = np.zeros(work.shape[:2], bool)
        if nadir > 0 and is_panorama(work.shape):  # the photographer under the camera, seen from above
            view = down_view(work, max(256, max_side * 3 // 4), nadir_fov)
            seen = people_mask(eng.detect_many(view, list(dict.fromkeys(list(labels) + list(attach)))),
                               view.shape[:2], labels, attach, threshold, touch, 1)  # p287: 1 px, the shoe tips
            low = band_from_view(seen, work.shape, nadir, nadir_fov)
        if split is not None:
            me, others = split_people(dets, work.shape[:2], masked, attach, threshold, touch, hands)
            return rgb.shape[:2], np.stack([me | low, others & ~low]), counts  # low: the one holding the camera
        return rgb.shape[:2], people_mask(dets, work.shape[:2], masked, attach, threshold, touch, 0) | low, counts

    from src.core.propagation import LOW_SCORE, WARN_AREA_RATIO, change_warnings

    last: Dict[str, float] = {}  # the people share of the frame before, a camera folder each
    last_mask: Dict[str, np.ndarray] = {}  # and its mask (p184)

    def warnings(key, found, note):
        """Why a frame is worth a look (p149): the people's area jumped from the frame before in its folder
        (more than WARN_AREA_RATIO either way, as the app's propagation), went empty, union propagation
        added more than ADDED_WARN of the frame, or SAM2 was unsure of a piece it carried in (score below the
        app's LOW_SCORE, measured in p156: p157), or the mask changed a lot from the frame before by the app's
        checks (iou_drop, moved, pieces: p183, here p184; the app compares with the frame it carried from)."""
        f = _folder(key)
        area = float(found.mean())
        before, last[f] = last.get(f), area
        before_mask, last_mask[f] = last_mask.get(f), found
        warn = []
        if before:
            if area == 0:
                warn.append("empty")
            elif not 1.0 / WARN_AREA_RATIO <= area / before <= WARN_AREA_RATIO:
                warn.append("area_jump")
        if note.get("added", 0) > ADDED_WARN:
            warn.append("added_big")
        if note.get("score", 1.0) < LOW_SCORE:
            warn.append("low_score")
        return warn + change_warnings(found, before_mask)

    def finish(key, people, size, note):
        if people.ndim == 3:  # --split: the photographer, everyone else
            people, rest = people
            rest = resize_mask(grow_mask(rest, grow), size)
            target = split / b.name(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_png(target, rest if invert else ~rest)
            note = dict(note, others=round(float(rest.mean()), 4))
        found = resize_mask(grow_mask(people, grow), size)
        if bottom > 0:
            found[int(round(size[0] * (1 - bottom / 100))):] = True
        keep = ~found
        if and_with is not None:
            keep = _multiply(keep, and_with, b.name(key), missing, key)
        area = float(found.mean())
        warn = warnings(key, found, note)
        return (~keep if invert else keep), dict(note, people=round(area, 4), **({"warn": warn} if warn else {}))

    def make(key):
        size, people, counts = detect(key)
        return finish(key, people, size, {"source": "sam3", "found": counts})

    def what(note):
        if "found" in note and "from_keyframes" in note:
            how = ", ".join(f"{k} {v}" for k, v in note["found"].items()) or "nothing found"
            how += f" + propagated from {note['from_keyframes']} keyframe(s) (+{100 * note['added']:.2f}%)"
        elif "from_keyframes" in note:
            how = f"propagated from {note['from_keyframes']} keyframe(s)"
        else:
            how = ", ".join(f"{k} {v}" for k, v in note["found"].items()) or "nothing found"
        rest = f" (others {100 * note['others']:.1f}%)" if "others" in note else ""
        warn = f"  ! {', '.join(note['warn'])}" if note.get("warn") else ""
        return f"masked {100 * note['people']:.1f}%{rest}  {how}{warn}"

    late = bool(every and b.todo)  # SAM3 on the keyframes now, the propagation after the yield
    if late:
        make = _keyframe_maker(b, images, every, detect, finish, max_side, device,
                               propagate or functools.partial(_default_propagate(), predictor=models.video), log,
                               dense=union)
        # shortcut: the keyframes' masks (and --union's every frame) wait in memory until the second half;
        # fine for keyframes, --union over many big datasets could fill the RAM: write them out then
        yield
    report = b.run(make, what)
    if not late:
        yield
    warned: Dict[str, int] = {}
    for n in report["frames"].values():
        for w in n.get("warn", []):
            warned[w] = warned.get(w, 0) + 1
    report["warned"] = warned
    if warned:
        log("worth a look: " + ", ".join(f"{k} {v}" for k, v in warned.items()) + " (frames' \"warn\" in the report)")
    if every:
        report["keyframe_count"] = sum(1 for n in report["frames"].values()
                                       if "found" in n and "from_keyframes" not in n)
    if and_with is not None:
        report["and_with_missing"] = missing
        if missing:
            log(f"{len(missing)} image(s) had no mask in {and_with}: the people alone were written for them")
    if own:
        models.close()
    return report


def _default_propagate():
    from src.engine.video import propagate

    return propagate


def _keyframe_maker(b: "Batch", images: Path, every: int, detect, finish, max_side: int, device: str, propagate,
                    log, dense: bool = False):
    """``make`` for :func:`person_folder` with keyframes: SAM3 on every keyframe first, then
    each camera folder's frames in order from :func:`propagated`. *dense* (``--union``): SAM3 on every frame
    to be written too, each one's mask the union of its own and the propagated one."""
    from src.engine.imageio import read_rgb

    todo = set(b.todo)
    folders: Dict[str, List[str]] = {}
    for k in b.keys:
        folders.setdefault(_folder(k), []).append(k)
    marks: Dict[str, Dict[int, np.ndarray]] = {}
    sizes: Dict[str, tuple] = {}
    found: Dict[str, dict] = {}
    own: Dict[str, np.ndarray] = {}  # dense: SAM3's own mask of a frame between keyframes
    t = time.time()
    total = sum(sum(i in pk or (dense and k in todo) for i, k in enumerate(ks))
                for ks in folders.values() for pk in [set(keyframe_indices(len(ks), every))])
    done = 0
    for folder, keys in folders.items():
        marks[folder] = {}
        picks = set(keyframe_indices(len(keys), every))
        for i, key in enumerate(keys):
            if i in picks:
                done += 1
                _tick(log, "SAM3 keyframes", done, total, t)
                sizes[key], marks[folder][i], found[key] = detect(key)
            elif dense and key in todo:
                done += 1
                _tick(log, "SAM3 keyframes", done, total, t)
                sizes[key], own[key], found[key] = detect(key)
    log(f"SAM3 on {sum(len(m) for m in marks.values())} keyframe(s) (every {every})"
        + (f" and {len(own)} frame(s) between" if dense else "") + f" in {time.time() - t:.0f} s; "
        "SAM2 propagation between them")
    drifts: Dict[str, Dict[int, dict]] = {f: {} for f in folders}  # P5 (p186)
    streams = {f: propagated(images, keys, marks[f], lambda i, ks=keys: ks[i] in todo, max_side, device, propagate,
                             drift=drifts[f])
               for f, keys in folders.items()}
    where = {k: (f, i) for f, keys in folders.items() for i, k in enumerate(keys)}

    def make(key):
        folder, i = where[key]
        for j, people, srcs, score in streams[folder]:
            if j == i:
                break
        else:
            raise RuntimeError("propagation ended before this frame")
        hits = len(srcs)
        came = {"from": [{"key": folders[folder][k], "dir": d} for k, d in srcs]} if srcs else {}
        if score is not None:
            came["score"] = round(score, 3)
        if key in own:
            mine = own.pop(key)
            if people.shape != mine.shape:  # the propagated mask at another working size
                people = np.stack([cv2.resize(p.astype(np.uint8), mine.shape[::-1][:2], interpolation=cv2.INTER_NEAREST) > 0
                                   for p in (people if people.ndim == 3 else people[None])]).reshape(mine.shape)
            both = mine | people
            added = float((both & ~mine).mean()) if mine.ndim == 2 else float((both[0] & ~mine[0]).mean())
            return finish(key, both, sizes[key], {"source": "union", "found": found[key], "from_keyframes": hits,
                                                  **came, "added": round(added, 4)})
        if key in found:
            d = drifts[folder].pop(i, None)
            drift = {"drift": dict(d, **{"from": folders[folder][d["from"]]})} if d else {}
            return finish(key, people, sizes[key], {"source": "keyframe", "found": found[key], **drift})
        return finish(key, people, read_rgb(images / key).shape[:2],
                      {"source": "propagated", "from_keyframes": hits, **came})

    return make


def probe_folder(images: Path, out: Path, person, recursive: bool = False, also: Sequence[str] = (),
                 frames: int = 8, reference: Optional[Path] = None, inside: Optional[float] = None,
                 model: Path = SAM3_MODEL, device: str = "cuda", models=None, log=print) -> dict:
    """The ``probe`` command: *person*'s prompts (a :class:`PersonStep`) and *also* tried on *frames* frames
    per camera folder; contact sheets and ``probe.json`` go to *out*. Returns the report. *models* as in
    :func:`person_folder`."""
    from src.batchmask.probe import pick_frames, probe
    from src.engine.imageio import find_images, image_key

    paths = find_images(images, recursive=recursive)
    if not paths:
        raise SystemExit(f"No images in {images}" + ("" if recursive else " (sub-folders: --recursive)"))
    keys = pick_frames([image_key(images, p) for p in paths], frames)
    t = time.time()
    own = models is None
    if own:
        models = _models(device, model, log)
    try:
        eng = models.sam3()
        log(f"trying {len(keys)} frame(s)")
        report = probe(images, keys, eng.detect_many, person, also, reference, out, inside, log)
    finally:
        if own:
            models.close()
    report.update(command="probe", version=app_version(), images=str(images),
                  reference=str(reference) if reference else None, seconds=round(time.time() - t, 1))
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


RUN_FOLDERS = {"people": "people_masks", "masks": "masks", "sfm": "masks_sfm", "sky": "sky_masks",
               "pole": "fixed_source_masks", "fixed": "fixed_masks", "cars": "car_masks"}


def run_folders(preset, out: Path) -> Dict[str, Path]:
    """Where ``run`` writes: ``masks/`` (black = ignored: the layers multiplied), ``masks_sfm/`` (the same with
    the lens's SfM circle, p130) and ``sky_masks/`` (white = sky). The layers (p243), white = keep: ``people_masks/``
    (SAM3's people alone), ``fixed_masks/`` (values: the vote over ``fixed_source_masks/``, the bottom band) and
    ``car_masks/`` (p244: SAM3's cars, same call as the people);
    with one layer alone, the people go straight to ``masks/``."""
    f: Dict[str, Path] = {}
    p = preset.person
    fixed = p is not None and (bool(p.fixed) or p.bottom > 0 or bool(p.fixed_image))
    if p is not None and p.fixed:  # p240: what the fixed mask is voted from
        f["pole"] = out / RUN_FOLDERS["pole"]
    if p is not None:
        f["person"] = out / RUN_FOLDERS["people" if preset.lens is not None or fixed or p.cars else "masks"]
    if p is not None and p.cars:
        f["cars"] = out / RUN_FOLDERS["cars"]
    if fixed:
        f["fixed"] = out / RUN_FOLDERS["fixed"]
    if preset.lens is not None:
        f["lens"] = out / RUN_FOLDERS["masks"]
        if preset.lens.sfm_radius is not None:
            f["sfm"] = out / RUN_FOLDERS["sfm"]
    elif fixed or "cars" in f:
        f["compose"] = out / RUN_FOLDERS["masks"]
    if preset.sky is not None:
        f["sky"] = out / RUN_FOLDERS["sky"]
    return f


def run_folder(images: Path, out: Path, preset, recursive: bool = False, names: str = "name",
               existing: str = "stop", sam3_model: Path = SAM3_MODEL, sky_model: Path = SKY_MODEL,
               device: str = "cuda", recompose: bool = False, models=None, log=print) -> dict:
    """The ``run`` command: every step of *preset* (a :class:`MaskPreset`) into the scene folder *out*.
    Masks already in any of its folders stop it before anything runs (unless *existing* says otherwise).
    *recompose* (p243): the SAM steps (people, sky) left as they are, the steps from values (fixed layer, lens
    circles) made again over the old ones and multiplied into ``masks/``: seconds, no GPU.
    *models* as in :func:`person_folder` (``run --jobs``: one for every dataset, p247)."""
    g = run_steps(images, out, preset, recursive, names, existing, sam3_model, sky_model, device, recompose,
                  models, log)
    next(g)
    next(g)
    return _resume(g)


def run_steps(images: Path, out: Path, preset, recursive: bool = False, names: str = "name",
              existing: str = "stop", sam3_model: Path = SAM3_MODEL, sky_model: Path = SKY_MODEL,
              device: str = "cuda", recompose: bool = False, models=None, log=print):
    """:func:`run_folder` in three parts with a yield between (p247, p248): every SAM3 step (the sky's SAM3
    part, the people's keyframes); the people's SAM2 propagation and the steps from values (``masks\\`` done,
    :data:`PERSON_DONE` logged); the rest of the sky (By Color, SAM2, the CPU steps), the longest.
    ``run --jobs`` runs every dataset's part before any next part."""
    folders = run_check(preset, out, existing, recompose)
    if recompose:
        existing = "overwrite"
    own = models is None
    if own:
        models = _models(device, sam3_model, log)
    try:
        report = yield from _run_steps(images, out, preset, folders, recursive, names, existing, sam3_model,
                                       sky_model, device, recompose, models, log)
    finally:
        if own:
            models.close()
    report["models"] = dict(models.loads)
    return report


def run_check(preset, out: Path, existing: str = "stop", recompose: bool = False) -> Dict[str, Path]:
    """:func:`run_folders`, or SystemExit when there is nothing to do or masks are already there (*existing*
    "stop"): checked for every dataset of ``run --jobs`` before any runs."""
    folders = run_folders(preset, out)
    if not folders:
        raise SystemExit(f"Preset {preset.name} has no steps (person, lens, sky): nothing to do.")
    for pic in (preset.person.fixed_image.values() if preset.person is not None else ()):  # p302: before SAM3
        if not Path(pic).is_file() or _read_mask(Path(pic)) is None:
            raise SystemExit(f"fixed_image {pic}: not found or not an image")
    if recompose:
        if "fixed" not in folders and "lens" not in folders:
            raise SystemExit(f"Preset {preset.name} has no fixed layer or lens step: nothing to recompose.")
        need = [folders[k] for k in ("person", "pole", "cars") if k in folders]
        empty = [str(p) for p in need if not (p.is_dir() and any(p.rglob("*.png")))]
        if empty:
            raise SystemExit(f"Nothing to recompose from: no masks in {', '.join(empty)} (run it once first).")
    elif existing == "stop":
        full = [f"{p} ({sum(1 for _ in p.rglob('*.png'))} PNG)" for p in dict.fromkeys(folders.values())
                if p.is_dir() and any(p.rglob("*.png"))]
        if full:
            raise SystemExit("Masks already there: " + ", ".join(full) + ". Nothing done. "
                             "--skip-existing to carry on, --overwrite to replace them, or another --out.")
    return folders


def _run_steps(images, out, preset, folders, recursive, names, existing, sam3_model, sky_model, device, recompose,
               models, log) -> dict:
    log(f"Preset {preset.name}" + (f" ({preset.title})" if preset.title else ""))
    for line in preset.summary().splitlines():
        log("  " + line)
    if preset.checked_on:
        log("  checked on: " + " | ".join(preset.checked_on))
    else:
        log("  not checked on any data yet: look at the results (or probe first)")
    t = time.time()
    steps: Dict[str, dict] = {}
    common = dict(recursive=recursive, names=names, existing=existing, log=log)
    layers = [folders[k] for k in ("person", "cars", "fixed") if k in folders]
    sky = None
    if preset.sky is not None and not recompose:  # p247: first, SAM3 (the sky does not use the people)
        s = preset.sky
        log(f"--- sky, SAM3 -> {folders['sky']}")
        sky = sky_steps(images, folders["sky"], threshold=s.threshold, grow=s.grow, top_only=s.top_only,
                        refine=s.refine, edges=s.edges, max_side=s.max_side, model_path=sky_model,
                        color=s.color, tree_tips=s.tree_tips, auto_blue=s.auto_blue,
                        auto_rules=s.auto_rules, remove_labels=s.remove_labels,
                        remove_threshold=s.remove_threshold, sam3_model=sam3_model, device=device,
                        sam3_sky=s.sam3_sky, sam3_sky_threshold=s.sam3_sky_threshold, floaters=s.floaters,
                        outside_trees=s.outside_trees, wires=s.wires, models=models, model_input=s.model_input,
                        **common)
        next(sky)
    person = None
    if preset.person is not None and not recompose:
        p = preset.person
        apart = [f"{'; '.join(w)} alone -> {folders[k].name}/" for w, k in ((p.fixed, "pole"), (p.cars, "cars"))
                 if k in folders]
        log(f"--- person -> {folders['person']}" + (f" ({', '.join(apart)})" if apart else ""))
        person = person_steps(images, folders["person"], labels=p.labels, attach=p.attach,
                              threshold=p.threshold, grow=p.grow, max_side=p.max_side, touch=p.touch,
                              keyframes=p.keyframes, union=p.union, model=sam3_model, device=device,
                              pole=p.fixed, pole_out=folders.get("pole"), cars=p.cars,
                              cars_out=folders.get("cars"), nadir=p.nadir, seam=p.seam, nadir_fov=p.nadir_fov,
                              stick=p.stick, models=models, **common)
        next(person)
    took = time.time() - t
    yield  # SAM3 done; ``run --jobs`` does every dataset's up to here first
    t = time.time() - took
    if person is not None:
        steps["person"] = _resume(person)
    if "fixed" in folders:  # after the people: the vote needs every frame's pole
        p = preset.person
        log(f"--- fixed -> {folders['fixed']}")
        steps["fixed"] = fixed_layer(images, folders["fixed"], folders.get("pole"), p.fixed_share, p.fixed_grow,
                                     p.bottom, pictures=p.fixed_image, **common)
    if preset.lens is not None:
        c = preset.lens
        log(f"--- lens -> {folders['lens']}" + (f" (with {', '.join(f.name + '/' for f in layers)})" if layers else ""))
        steps["lens"] = lens_folder(images, folders["lens"], margin=c.margin, samples=c.samples,
                                    circle=None if c.radius is None else {"radius": c.radius, "cx": c.cx, "cy": c.cy},
                                    and_with=layers, **common)
        if "sfm" in folders:  # p130: the tight circle for SfM alone, the people in too
            log(f"--- lens, SfM circle -> {folders['sfm']}")
            steps["sfm"] = lens_folder(images, folders["sfm"], margin=0.0,
                                       circle={"radius": c.sfm_radius, "cx": c.sfm_cx, "cy": c.sfm_cy},
                                       and_with=layers, **common)
    if "compose" in folders:
        log(f"--- compose -> {folders['compose']} ({', '.join(f.name + '/' for f in layers)})")
        steps["compose"] = compose_folder(images, folders["compose"], layers, **common)
    if steps:  # p248: the batch tool may open the people's review here, while the sky goes on
        log(f"{PERSON_DONE} ({', '.join(steps)}: written; masks\\ never has the sky)")
        sys.stdout.flush()  # read live through a pipe
    took = time.time() - t
    yield  # the people done; ``run --jobs`` does every dataset's up to here before any sky
    t = time.time() - took
    if sky is not None:
        log(f"--- sky, the rest -> {folders['sky']}")
        steps["sky"] = _resume(sky)
    return {
        "command": "run", "version": app_version(), "images": str(images), "out": str(out),
        "preset": preset.to_dict(), "folders": {k: str(v) for k, v in folders.items()}, "steps": steps,
        "written": sum(r["written"] for r in steps.values()),
        "skipped_existing": sum(r["skipped_existing"] for r in steps.values()),
        "failed": [dict(f, step=s) for s, r in steps.items() for f in r["failed"]],
        "seconds": round(time.time() - t, 1),
    }


def _common(p: argparse.ArgumentParser, what: str) -> None:
    p.add_argument("images", type=Path, help="Image folder")
    p.add_argument("--out", type=Path, required=True, help="Mask folder (made if missing)")
    p.add_argument("--recursive", action="store_true", help="Also the sub-folders (cam0/, cam1/), kept in --out")
    p.add_argument("--names", choices=("name", "stem"), default="name",
                   help="name: 00011.jpg.png (COLMAP, default); stem: 00011.png")
    p.add_argument("--invert", action="store_true", help=what)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--skip-existing", action="store_true", help="Leave masks already in --out, make the rest")
    how.add_argument("--overwrite", action="store_true", help="Replace masks already in --out")
    p.add_argument("--report", type=Path, help="Write the run's report (JSON) here")


def _preset_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", help="A masking preset by name ('preset list') or a .json file: its settings for this "
                                    "step, the options given here changing them")


def _person_options(p: argparse.ArgumentParser) -> None:
    from src.core.people import ATTACH, GROW, PERSON, THRESHOLD, TOUCH

    p.add_argument("--labels", help=f"SAM3 text prompts always masked, ';'-separated (default {PERSON})")
    p.add_argument("--attach", help=f"Prompts masked only where they touch the above (default {';'.join(ATTACH)}; "
                                    "\"\" = none)")
    p.add_argument("--stick", help="Prompts for a selfie stick, ';'-separated (e.g. \"black pole\"): masked, but only "
                                   "the pieces reaching the bottom centre of the frame (default none)")
    p.add_argument("--threshold", type=float, help=f"Detection score to keep (default {THRESHOLD})")
    p.add_argument("--touch", type=int, help=f"How near (px at 1024) an --attach find must be (default {TOUCH})")
    p.add_argument("--grow", type=int, help=f"Grow the mask by px at 1024 px (default {GROW})")
    p.add_argument("--max-side", type=int, help="Working resolution's longer side (default 1024)")
    p.add_argument("--bottom", type=float, help="Also mask this %% of the image height at the bottom (a 360 "
                                                "panorama's nadir: the stretched hand and pole; default 0)")
    p.add_argument("--nadir", type=float, help="2:1 panoramas: in this %% at the bottom look for the people again "
                                               "in the frame seen straight down, mask only them there (at most "
                                               "the whole down view past its reach, 41.7 at --nadir-fov 150; default 0)")
    p.add_argument("--nadir-fov", type=float, help="2:1 panoramas: degrees across the down view, an equidistant "
                                                   "fisheye, 60-180, clamped (default 150)")
    p.add_argument("--seam", type=float, nargs="?", const=0.25, default=None, metavar="SHARE",
                   help="2:1 panoramas: ask SAM3 with the left edge copied after the right, so a person crossing "
                        "the seam is one piece; SHARE of the width copied, 0.05-1 (alone: 0.25; default off)")


def _hands(text: Optional[str]) -> Tuple[str, ...]:
    from src.core.people import HANDS

    if text is None:
        return HANDS
    return tuple(t.strip() for t in text.split(";") if t.strip())


def _gpu_options(p: argparse.ArgumentParser, model: str = "--model") -> None:
    p.add_argument(model, dest="sam3_model", type=Path, default=SAM3_MODEL, help=f"sam3.pt (default {SAM3_MODEL})")
    p.add_argument("--cpu", action="store_true", help="Run SAM3 on the CPU (very slow)")
    p.add_argument("--gpu-anyway", action="store_true",
                   help=f"Start even with less than {GPU_NEEDED:.0f} GB of GPU memory free")


# what the default steps are when no preset is given: the measured defaults of src/core/people.py
def _default_person():
    from src.batchmask.presets import PersonStep
    from src.core.people import ATTACH, GROW, PERSON, THRESHOLD, TOUCH

    # p286: no "black pole" without a preset (it finds lamps and power lines too): the stick is a fixed mask by vote
    return PersonStep(labels=[PERSON], attach=list(ATTACH), threshold=THRESHOLD, touch=TOUCH, grow=GROW)


COLOR_KEYS = {"color_samples", "color_tol", "color_tols", "color_use", "color_not", "color_samples_out", "color_tol_out",
              "bright_range", "bright_use", "bright_not", "range_join", "color_invert", "color_band",
              "color_band_on", "color_action"}


def color_preset(value: str) -> dict:
    """By Color settings for ``sky --color-preset``: a .json file of them, else the name of a preset saved in the
    app's By Color panel (config.local.json ``color_presets``)."""
    p = Path(value)
    if p.suffix.lower() == ".json":
        if not p.is_file():
            raise ValueError(f"no such file: {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"--color-preset takes a .json file here (no app settings): {value}")
    if not isinstance(d, dict):
        raise ValueError(f"By Color settings are a JSON object: {value}")
    bad = sorted(set(d) - COLOR_KEYS)
    if bad:
        raise ValueError(f"unknown By Color setting(s) in {value}: {', '.join(bad)}")
    return dict(d)


def _settings(parser: argparse.ArgumentParser, args, step: str):
    """(*step*'s settings: the preset's, else the defaults, changed by the options given; the preset or None)."""
    from dataclasses import asdict

    from src.batchmask.presets import STEPS, find_preset, split

    preset = None
    if getattr(args, "preset", None):
        try:
            preset = find_preset(args.preset)
        except ValueError as e:
            parser.error(str(e))
    base = getattr(preset, step, None) if preset is not None else None
    if base is None:
        base = _default_person() if step == "person" else STEPS[step]()
        if preset is not None:
            print(f"Preset {preset.name} has no {step} step: the defaults, changed by the options given")
    values = asdict(base)
    for k in values:
        v = getattr(args, k, None)
        if v is not None:
            values[k] = split(v) if k in ("labels", "attach", "remove_labels", "stick") else v
    if getattr(args, "no_color", False):
        values["color"] = None
    elif getattr(args, "color_preset", None):
        try:
            values["color"] = color_preset(args.color_preset)
        except ValueError as e:
            parser.error(str(e))
    try:
        return STEPS[step](**values), preset
    except ValueError as e:  # a value out of range
        parser.error(str(e))


def _device(parser: argparse.ArgumentParser, args, sam3: bool = True, need: float = GPU_NEEDED) -> str:
    """cuda, or cpu with --cpu; refuses when another job (a training) holds the GPU. *sam3*: SAM3 runs (person),
    else SAM2 alone (sky after By Color); *need*: GB of GPU memory free to start."""
    if sam3 and not args.sam3_model.is_file():
        parser.error(f"SAM3 model not found: {args.sam3_model}")
    if not sam3 and not SAM2_MODEL.is_file():
        parser.error(f"SAM2 model not found: {SAM2_MODEL}")
    if args.cpu:
        return "cpu"
    free = gpu_free_gb()
    if free is None:
        parser.error("no CUDA GPU (--cpu to run on the CPU, very slowly)")
    if free < need and not args.gpu_anyway:
        raise SystemExit(f"Only {free:.1f} GB of GPU memory is free ({need:.0f} needed): another GPU "
                         "job (a training? a viewer?) is running. Nothing done. Free the GPU or wait for it; "
                         "--cpu (slow) or --gpu-anyway.")
    return "cuda"


def _run_jobs(parser: argparse.ArgumentParser, args) -> List[Tuple[Path, Path, object]]:
    """``run``'s datasets as (images, out, preset): the one on the command line, or each of ``--jobs`` (p247;
    relative folders are from the file's folder, a dataset with no "preset" takes ``--preset``)."""
    from src.batchmask.presets import find_preset

    def preset(name):
        if not name:
            parser.error("--preset is needed (or a \"preset\" in every --jobs dataset)")
        try:
            return find_preset(name)
        except ValueError as e:
            parser.error(str(e))

    if args.jobs is None:
        if args.images is None or args.out is None:
            parser.error("run needs the image folder and --out (or --jobs)")
        return [(args.images, args.out, preset(args.preset))]
    if args.images is not None or args.out is not None:
        parser.error("--jobs takes the folders from its file: no image folder or --out with it")
    try:
        items = json.loads(args.jobs.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        parser.error(f"--jobs: {e}")
    if not isinstance(items, list) or not items or \
            not all(isinstance(j, dict) and j.get("images") and j.get("out") for j in items):
        parser.error("--jobs: a JSON list of {\"images\": ..., \"out\": ...} expected")
    base = args.jobs.parent
    jobs = [(base / j["images"], base / j["out"], preset(j.get("preset") or args.preset)) for j in items]
    for images, _, _ in jobs:
        if not images.is_dir():
            parser.error(f"--jobs: not a folder: {images}")
    return jobs


def _preset_command(parser: argparse.ArgumentParser, args) -> int:
    from dataclasses import asdict

    from src.batchmask.presets import (MaskPreset, PersonStep, broken_presets, find_preset, list_presets, save_preset,
                                       split, user_dir, with_changes)

    try:
        if args.action == "list":
            for pr in list_presets():
                where = "built-in" if pr.builtin else str(pr.path)
                print(f"{pr.name:<28} {', '.join(pr.steps) or '-':<18} {'checked' if pr.checked_on else 'NOT CHECKED':<12} "
                      f"{pr.title}  [{where}]")
            for bad in broken_presets():
                print(f"(unreadable) {bad}")
            print(f"Your presets: {user_dir()}")
            return 0
        if args.action == "show":
            pr = find_preset(args.name)
            if args.json:
                print(json.dumps(pr.to_dict(), indent=2, ensure_ascii=False))
                return 0
            print(f"{pr.name}: {pr.title}" + (f"\n{pr.description}" if pr.description else ""))
            print(pr.summary())
            print("Checked on: " + ("\n  " + "\n  ".join(pr.checked_on) if pr.checked_on else
                                    "nothing yet: probe it on your frames"))
            print(f"File: {pr.path}" + (" (built-in)" if pr.builtin else ""))
            return 0
        # save
        base = find_preset(args.base) if args.base else MaskPreset(name=args.name, person=PersonStep())
        person = {k: (split(v) if k in ("labels", "attach") else v)
                  for k in asdict(PersonStep()) if (v := getattr(args, k, None)) is not None}
        changes = {"person": person if person else (asdict(base.person) if base.person else None)}
        if args.margin is not None or args.radius is not None:
            changes["lens"] = {k: v for k, v in (("margin", args.margin), ("radius", args.radius)) if v is not None}
        if args.sky_threshold is not None:
            changes["sky"] = {"threshold": args.sky_threshold}
        for step in ("person", "lens", "sky"):
            if getattr(args, f"no_{step}"):
                changes[step] = None
        pr = with_changes(base, name=args.name, **changes)
        pr.title = args.title if args.title is not None else (f"{base.title} (changed)" if args.base else "")
        if args.description is not None:
            pr.description = args.description
        elif args.base:
            pr.description = f"From {base.name}. " + base.description
        pr.checked_on = list(args.checked_on or [])  # what the base was checked on is not this one's
        path = save_preset(pr, args.to, overwrite=args.overwrite)
    except (ValueError, FileExistsError) as e:
        parser.error(str(e))
    print(f"Saved {path}\n{pr.summary()}")
    if not pr.checked_on:
        print("Not checked on any data: probe it (--reference with hand-checked masks), then --checked-on to note it.")
    return 0


def _truth_command(parser: argparse.ArgumentParser, args) -> int:
    from src.batchmask import truth as T
    from src.batchmask.presets import split

    if args.action == "make":
        if not args.images.is_dir():
            parser.error(f"not a folder: {args.images}")
        if not args.model.is_file():
            parser.error(f"sky model not found: {args.model}")
        keys = split(args.frames)
        missing = [k for k in keys if not (args.images / k).is_file()]
        if missing:
            parser.error(f"not in {args.images}: {', '.join(missing)}")
        from src.core.sky_edges import sky_edges
        from src.core.special import SKY, SkyModel, Special, sky_maps, sky_mask
        from src.engine.imageio import to_working

        model, sp = SkyModel(args.model), Special.new(SKY)

        def draft(rgb):
            _prob, refined = sky_maps(model, to_working(rgb, 1024))
            return sky_edges(sky_mask(refined, sp), rgb)

        try:
            m = T.make_set(args.images, keys, args.out, draft, args.per_frame, args.size, args.inside,
                           settings={"method": "cli sky defaults (skyseg, refine, full-resolution edges)",
                                     "version": app_version()})
        except FileExistsError as e:
            raise SystemExit(str(e))
        print(f"{len(m['crops'])} crop(s) in {args.out}: fix images/ in the app (drafts/ imports as an Object), "
              "export white = sky to images_masks/, then 'truth score'.")
        return 0
    if args.action == "auto":
        if not (args.truth / "manifest.json").is_file():
            parser.error(f"not a truth set (no manifest.json): {args.truth}")
        try:
            T.auto_set(args.truth, args.out, args.cut, args.max_de, app_version())
        except FileExistsError as e:
            raise SystemExit(str(e))
        print(f"Masks in {args.truth / args.out}, side by side in {args.truth / 'review'}: check them; fix the "
              "wrong ones in the app (import the folder as an Object) and export white = sky to images_masks/.")
        return 0
    for p in (args.truth, args.masks):
        if not p.is_dir():
            parser.error(f"not a folder: {p}")
    try:
        r = T.score(args.truth, args.masks, args.truth_masks, args.invert, args.invert_truth)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    print(T.table(r))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description=f"the masking tool {app_version()}, "
                                     "no window (for batch pipelines)")
    sub = parser.add_subparsers(dest="command", required=True)
    sky = sub.add_parser("sky", help="Sky masks for a folder, at full resolution",
                         description="A sky mask per image (white = sky), its edge decided on the full-size image.")
    _common(sky, "Black = sky, white = the rest")
    _preset_option(sky)
    sky.add_argument("--threshold", type=float, help="Sky above this %% of the model's map (default 50)")
    sky.add_argument("--grow", type=int, help="Grow (+) / shrink (-) the sky by px at 1024 px (default 0)")
    sky.add_argument("--top-only", dest="top_only", action="store_const", const=True,
                     help="Only sky touching the image's top edge")
    sky.add_argument("--no-refine", dest="refine", action="store_const", const=False,
                     help="The model's map without its edge refinement")
    sky.add_argument("--no-edges", dest="edges", action="store_const", const=False,
                     help="Scale the working mask up (nearest) instead of deciding the edge at full resolution")
    sky.add_argument("--max-side", type=int, help="Working resolution's longer side (default 1024)")
    sky.add_argument("--model-input", dest="model_input", type=int,
                     help="The square side the sky model sees the working image at (default 640; 320 = before p304, "
                          "misses small sky pieces cut off behind buildings)")
    sky.add_argument("--color-preset", help="Put By Color on each full-size mask, as the app does: a preset saved in "
                                            "the app's By Color panel, by name, or a .json file of those settings")
    sky.add_argument("--no-color", action="store_true", help="No By Color, even if --preset has it")
    # p110's tree tips rule is gone since p194; both flags are still taken (and ignored) for older command lines
    sky.add_argument("--tree-tips", dest="tree_tips", action="store_const", const=True, help=argparse.SUPPRESS)
    sky.add_argument("--no-tree-tips", dest="tree_tips", action="store_const", const=False, help=argparse.SUPPRESS)
    sky.add_argument("--no-floaters", dest="floaters", action="store_const", const=False,
                     help="With By Color, leave the small bluish not-sky islands far out in open sky (cloud "
                          "shadows, flare lines; by default they are filled)")
    sky.add_argument("--auto-rules", dest="auto_rules", action="store_const", const=True,
                     help="With By Color, pick its brightness range and colors (a tolerance each) from this dataset's "
                          "frames instead of the preset's; its band and action stay (the default)")
    sky.add_argument("--no-auto-rules", dest="auto_rules", action="store_const", const=False,
                     help="With By Color, use the preset's brightness range and colors (with this dataset's saturated "
                          "sky blues added, unless --no-auto-blue)")
    sky.add_argument("--no-auto-blue", dest="auto_blue", action="store_const", const=False,
                     help="With --no-auto-rules, use the preset's colors alone (by default this dataset's saturated "
                          "sky blues are added, picked from a few frames)")
    sky.add_argument("--remove-labels", help="An optional last step: what SAM3 finds for these ';'-separated prompts "
                                             "is taken out of the sky (e.g. \"building;wall;water\"; SAM3 on every "
                                             "frame: about 3 GB more and 2.8 s a frame)")
    sky.add_argument("--remove-threshold", type=float, help="Their detection score to keep (default 0.4)")
    sky.add_argument("--sam3-sky", type=int, nargs="?", const=32, metavar="PX",
                     help="An optional step: what SAM3 finds for \"sky\", shrunk by PX (default 32; px of a 3840 px frame, scaled to the image) "
                          "is added to the sky, as SAM2 adds (sure sky only; before --remove-labels). SAM3 on every "
                          "frame: about 3 GB more")
    sky.add_argument("--sam3-sky-threshold", type=float, help="Its detection score to keep (default 0.3)")
    sky.add_argument("--outside-trees", type=int, nargs="?", const=150, metavar="PX",
                     help="An optional step: sky pieces over PX (default 150, of a 3840 px frame) from the main sky and outside what SAM3 "
                          "finds for trees are taken out (white flowers on the ground; also some real sky in wide "
                          "gaps between trees). SAM3 on every frame: about 3 GB more")
    sky.add_argument("--wires", type=int, nargs="?", const=4, metavar="PX",
                     help="An optional step: thin dark power lines in the sky are taken out, grown by PX (default 4, "
                          "of a 3840 px frame; 0 = none). No model, a fraction of a second a frame")
    sky.add_argument("--sam3-model", type=Path, default=SAM3_MODEL, help=f"sam3.pt for --remove-labels and "
                                                                          f"--sam3-sky (default {SAM3_MODEL})")
    sky.add_argument("--model", type=Path, default=SKY_MODEL, help=f"skyseg.onnx (default {SKY_MODEL})")
    sky.add_argument("--cpu", action="store_true",
                     help="With --color-preset: run its SAM2 step on the CPU (about 10x slower than the GPU)")
    sky.add_argument("--gpu-anyway", action="store_true",
                     help=f"Start the SAM2 step even with less than {SKY_GPU_NEEDED:.0f} GB of GPU memory free")
    sky.add_argument("--workers", type=int, default=SKY_WORKERS, metavar="N",
                     help=f"Threads reading the next frames and making their sky model and By Color while SAM2 has "
                          f"one (default {SKY_WORKERS}; 0: one frame at a time). The same masks either way")

    lens = sub.add_parser("lens", help="Fisheye lens edge masks for a folder",
                          description="White = inside the image circle (trained on), black = outside it and its "
                                      "rim. The circle is found per camera folder.")
    _common(lens, "White = outside the circle (the edge to ignore), black = inside")
    _preset_option(lens)
    lens.add_argument("--margin", type=float,
                      help=f"Pull the circle in by this %% of its radius, over the soft, dark rim (default {LENS_MARGIN:g})")
    lens.add_argument("--samples", type=int,
                      help=f"Frames per camera folder the circle is found in (default {LENS_SAMPLES})")
    lens.add_argument("--radius", type=float, help="Set the circle instead of finding it: radius in %% of the "
                                                    "inscribed circle (100 = touches the shorter sides)")
    lens.add_argument("--cx", type=float, help="With --radius: center right of the middle, %% (default 0)")
    lens.add_argument("--cy", type=float, help="With --radius: center below the middle, %% (default 0)")
    lens.add_argument("--and-with", type=Path, help="Mask folder (white = keep, same names) to multiply in, "
                                                    "e.g. people masks: one masks/ folder comes out")

    person = sub.add_parser("person", help="People and what they carry (selfie stick, bag), SAM3 on the GPU",
                            description="Black = people, the selfie stick and their bags (what training ignores), "
                                        "white = the rest: the masks/ convention. The prompts that fit one rig may "
                                        "not fit another: see 'probe'.")
    _common(person, "White = people, black = the rest")
    _preset_option(person)
    _person_options(person)
    _gpu_options(person)
    person.add_argument("--and-with", type=Path, help="Mask folder (white = keep, same names) to multiply in, "
                                                      "e.g. the lens edge: one masks/ folder comes out")
    person.add_argument("--keyframes", type=int, metavar="N",
                        help="SAM3 only on every N-th frame of each camera folder (and its last), SAM2 propagation "
                             "in between (as the app's Propagate). Default 0 (or the preset's): SAM3 on every frame")
    person.add_argument("--union", action="store_true", default=None,
                        help="With --keyframes: SAM3 on every frame too, the propagation added on top (catches "
                             "what SAM3 misses in a frame; as slow as SAM3 on every frame). --keyframes 0 turns a preset's off")
    person.add_argument("--split", type=Path, metavar="DIR",
                        help="Only the photographer to --out (the pole, who touches it, their bag, a hand on the "
                             "pole or the lens rim); everyone else to DIR, black = people as in --out")
    person.add_argument("--hands", help="With --split: hand prompts, ';'-separated (default hand; \"\" = none)")

    fixed = sub.add_parser("fixed", help="A fixed mask per camera folder by vote (a selfie stick), from masks of it",
                           description="What the masks (of one thing, e.g. person --labels \"black pole\" --attach \"\") "
                                       "cover on the same pixels in most frames of each camera folder: a selfie stick "
                                       "stays, a street lamp found now and then goes. Written for every frame (white = "
                                       "keep), for person / lens --and-with.")
    fixed.add_argument("masks", type=Path, help="Mask folder (black = the thing, the masks/ convention; sub-folders "
                                                "are camera folders)")
    fixed.add_argument("--out", type=Path, required=True, help="Mask folder (made if missing)")
    fixed.add_argument("--share", type=float, default=60.0, help="%% of a camera's frames a pixel must be in "
                                                                 "(default 60)")
    fixed.add_argument("--grow", type=int, default=0, help="Grow the fixed mask by px (default 0)")
    fixed.add_argument("--white", action="store_true", help="The masks are white = the thing")
    fixed.add_argument("--overwrite", action="store_true", help="Replace masks already in --out")
    fixed.add_argument("--report", type=Path, help="Write the run's report (JSON) here")

    motion = sub.add_parser("motion", help="Let go of the people-mask pieces that surely stand still, from the SfM "
                                           "poses (after SfM; CPU)",
                            description="The people masks again (black = people), the pieces the SfM poses show "
                                        "standing still (posts, signs) white. Every piece's label (moving, static, "
                                        "static_plane, unknown) is in --report. Needs a model made with the people "
                                        "masked.")
    _common(motion, "White = people, black = the rest")
    motion.add_argument("--people", type=Path, required=True, help="People mask folder (black = people, same names)")
    motion.add_argument("--sparse", type=Path, required=True, help="COLMAP model folder (cameras.bin, images.bin, "
                                                                   "points3D.bin; its names = the images' keys)")
    motion.add_argument("--keep", type=Path, help="Mask folder (white = used, e.g. masks_sfm) where the background "
                                                  "is taken; default the whole frame")
    motion.add_argument("--judge-all", action="store_true",
                        help="Also frames whose only piece is the photographer (on the bottom edge, over 2 %%; "
                             "about 30 %% slower on a selfie-stick rig)")

    probe = sub.add_parser("probe", help="Try SAM3 prompts on a few frames before a run (contact sheets, a table)",
                           description="What each prompt finds on a few frames per camera folder: in how many "
                                       "frames, how sure, how much; with --reference (hand-checked masks/, people "
                                       "only) how well it matches. Look at the sheets, change the prompts, try "
                                       "again; --save-preset keeps them.")
    probe.add_argument("images", type=Path, help="Image folder")
    probe.add_argument("--out", type=Path, required=True, help="Folder for the contact sheets and probe.json")
    probe.add_argument("--recursive", action="store_true", help="Also the sub-folders (cam0/, cam1/)")
    _preset_option(probe)
    _person_options(probe)
    probe.add_argument("--also", default="", help="More prompts to measure, not put in the mask: candidates, "
                                                  "';'-separated (e.g. \"selfie stick;tripod;backpack\")")
    probe.add_argument("--frames", type=int, default=8, help="Frames per camera folder (default 8)")
    probe.add_argument("--reference", type=Path, help="Masks checked by hand (masks/ convention: black = people), "
                                                      "same names as the images")
    probe.add_argument("--inside", type=float, help="Compare with --reference only inside a centred circle of this "
                                                    "radius (%% of the inscribed circle), e.g. 90 when the reference "
                                                    "also blacks out the lens edge")
    probe.add_argument("--save-preset", metavar="NAME", help="Save the tried settings as your preset NAME (on top "
                                                              "of --preset), noting the --reference score")
    probe.add_argument("--overwrite-preset", action="store_true", help="With --save-preset: replace NAME")
    _gpu_options(probe)

    pre = sub.add_parser("preset", help="List, show or save masking presets",
                         description="Presets keep the prompts and settings a rig needs. Built-in ones ship with "
                                     "the app; yours go to mask_presets/ (or $SMS_MASK_PRESETS).")
    pre_sub = pre.add_subparsers(dest="action", required=True)
    pre_sub.add_parser("list", help="Every preset, yours first")
    show = pre_sub.add_parser("show", help="One preset's settings and what it was checked on")
    show.add_argument("name", help="Name or .json file")
    show.add_argument("--json", action="store_true", help="As JSON")
    save = pre_sub.add_parser("save", help="Save a preset of your own (from another one, changed)")
    save.add_argument("name", help="New preset's name (a file name)")
    save.add_argument("--from", dest="base", help="Start from this preset (name or .json)")
    _person_options(save)
    save.add_argument("--margin", type=float, help="Lens: rim margin, %% of the radius (adds a lens step)")
    save.add_argument("--radius", type=float, help="Lens: a fixed circle radius, %% (adds a lens step)")
    save.add_argument("--sky-threshold", type=float, help="Sky: threshold, %% (adds a sky step)")
    for step in ("person", "lens", "sky"):
        save.add_argument(f"--no-{step}", action="store_true", help=f"No {step} step")
    save.add_argument("--title", help="One line saying what it is for")
    save.add_argument("--description", help="Longer notes")
    save.add_argument("--checked-on", action="append", help="What it was checked on, with the result (repeatable)")
    save.add_argument("--to", type=Path, help="Folder to save in (default: your preset folder)")
    save.add_argument("--overwrite", action="store_true", help="Replace a preset of yours with this name")

    run = sub.add_parser("run", help="Every step of a preset into a scene folder (masks/, sky_masks/)",
                         description="People, lens edge and sky as a preset says, into --out: masks/ (black = "
                                     "ignored; people then the lens edge, the people kept in people_masks/), "
                                     "masks_sfm/ (the same with a tighter circle for SfM, when the preset's lens "
                                     "has one) and sky_masks/ (white = sky). Masks already there stop it before anything runs.")
    run.add_argument("images", type=Path, nargs="?", help="Image folder (not with --jobs)")
    run.add_argument("--preset", help="Preset name ('preset list') or .json file (with --jobs: for the datasets "
                                      "that name none)")
    run.add_argument("--out", type=Path, help="Scene folder: masks/, sky_masks/ go in it (not with --jobs)")
    run.add_argument("--jobs", type=Path,
                     help="A JSON list of datasets run in this one process, each model loaded once for all (p247): "
                          "[{\"images\": ..., \"out\": ..., \"preset\": ... (optional)}, ...]; the other options "
                          "here apply to every one. Every dataset is checked before any runs")
    run.add_argument("--recursive", action="store_true", help="Also the sub-folders (cam0/, cam1/), kept")
    run.add_argument("--names", choices=("name", "stem"), default="name",
                     help="name: 00011.jpg.png (COLMAP, default); stem: 00011.png")
    how = run.add_mutually_exclusive_group()
    how.add_argument("--skip-existing", action="store_true", help="Leave masks already there, make the rest")
    how.add_argument("--overwrite", action="store_true", help="Replace masks already there")
    how.add_argument("--recompose", action="store_true",
                     help="Leave the SAM steps' masks (people, sky) and make the ones from values again (the fixed "
                          "layer: vote and bottom band; the lens circles) into masks/: seconds, no GPU")
    run.add_argument("--report", type=Path, help="Write the run's report (JSON) here")
    run.add_argument("--sky-model", type=Path, default=SKY_MODEL, help=f"skyseg.onnx (default {SKY_MODEL})")
    _gpu_options(run, "--sam3-model")
    truth = sub.add_parser("truth", help="Sky ground truth: crops to fix by hand, and scores against them",
                           description="'make' cuts full-resolution crops where the sky's edge is hardest (with "
                                       "drafts to fix in this app); 'auto' makes careful masks of them from "
                                       "their colors to check by hand; 'score' compares any method's full-frame sky "
                                       "masks with the fixed crops (IoU, spill over tree tops, missed, edge F).")
    t_sub = truth.add_subparsers(dest="action", required=True)
    tm = t_sub.add_parser("make", help="Cut a truth set")
    tm.add_argument("images", type=Path, help="Image folder")
    tm.add_argument("--out", type=Path, required=True, help="New folder for the set (refused if it holds one)")
    tm.add_argument("--frames", required=True, help="Images, ';'-separated keys as in the folder (00429.jpg; "
                                                    "cam0/00429.jpg with sub-folders)")
    tm.add_argument("--per-frame", type=int, default=2, help="Crops per frame (default 2)")
    tm.add_argument("--size", type=int, default=768, help="Crop side in px (default 768: edited at full resolution)")
    tm.add_argument("--inside", type=float, default=90.0, help="Crops stay inside this %% of the inscribed circle "
                                                               "(default 90; 100+ for a non-fisheye)")
    tm.add_argument("--model", type=Path, default=SKY_MODEL, help=f"skyseg.onnx for the drafts (default {SKY_MODEL})")
    ta = t_sub.add_parser("auto", help="Careful sky masks of the crops from their colors, to check by hand")
    ta.add_argument("truth", type=Path, help="The truth set folder (manifest.json)")
    ta.add_argument("--out", default="candidates", help="Sub-folder for the masks (default candidates; "
                                                         "refused if it holds masks)")
    ta.add_argument("--cut", type=float, default=0.6, help="How much of a pixel must be sky (0-1, default 0.6: "
                                                           "mixed edge pixels go to the trees)")
    ta.add_argument("--max-de", type=float, default=22.0, help="Lab distance a sky pixel may have from the sky "
                                                               "around it (default 22; lower keeps more twigs)")
    ts = t_sub.add_parser("score", help="Score full-frame sky masks against a fixed truth set")
    ts.add_argument("truth", type=Path, help="The truth set folder (manifest.json)")
    ts.add_argument("masks", type=Path, help="Full-frame sky masks to score (white = sky; sub-folders as the images)")
    ts.add_argument("--truth-masks", type=Path, help="The fixed crops (default: images_masks/ or masks/ in the set)")
    ts.add_argument("--invert", action="store_true", help="The masks to score are black = sky")
    ts.add_argument("--invert-truth", action="store_true", help="The fixed crops are black = sky")
    ts.add_argument("--report", type=Path, help="Write the scores (JSON) here")
    args = parser.parse_args(argv)

    if args.command == "truth":
        return _truth_command(parser, args)
    if args.command == "preset":
        return _preset_command(parser, args)
    if args.command == "fixed":
        if not args.masks.is_dir():
            parser.error(f"not a folder: {args.masks}")
        report = fixed_folder(args.masks, args.out, args.share, args.grow, args.white,
                              "overwrite" if args.overwrite else "stop")
        print(f"{report['written']} mask(s) written to {args.out}, {report['seconds']} s")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        return 0
    if args.images is not None and not args.images.is_dir():  # None: run --jobs (each checked in _run_jobs)
        parser.error(f"not a folder: {args.images}")
    if args.command == "probe":
        step, preset = _settings(parser, args, "person")
        if args.reference is not None and not args.reference.is_dir():
            parser.error(f"not a folder: {args.reference}")
        if args.save_preset:
            from src.batchmask.presets import check_name

            try:
                check_name(args.save_preset)
            except ValueError as e:
                parser.error(str(e))
        device = _device(parser, args)
        from src.batchmask.presets import split
        from src.batchmask.probe import table

        report = probe_folder(args.images, args.out, step, recursive=args.recursive, also=split(args.also),
                              frames=args.frames, reference=args.reference, inside=args.inside,
                              model=args.sam3_model, device=device)
        print(table(report))
        print(f"Contact sheets: {args.out} ({', '.join(report['sheets'])})")
        if args.save_preset:
            from dataclasses import asdict

            from src.batchmask.presets import MaskPreset, save_preset, with_changes

            base = preset or MaskPreset(name=args.save_preset)
            pr = with_changes(base, name=args.save_preset, person=asdict(step))
            pr.title = (f"{base.title} (changed)" if preset else "") or f"From probe on {args.images.name}"
            r = report.get("against_reference")
            pr.checked_on = [f"{args.images} ({r['frames']} frames, probe): IoU {r['iou_mean']:.3f}, lowest "
                             f"{r['iou_min']:.3f}, missed {100 * r['missed_mean']:.1f} %"] if r else []
            try:
                path = save_preset(pr, overwrite=args.overwrite_preset)
            except (ValueError, FileExistsError) as e:
                print(f"Preset not saved: {e}")
                return 1
            print(f"Saved preset {pr.name}: {path}")
        return 0
    existing = "skip" if args.skip_existing else "overwrite" if args.overwrite else "stop"
    if getattr(args, "and_with", None) is not None:
        if not args.and_with.is_dir():
            parser.error(f"not a folder: {args.and_with}")
        if args.and_with.resolve() == args.out.resolve():
            parser.error("--and-with and --out must be different folders")
    if args.command == "sky":
        s, _ = _settings(parser, args, "sky")
        from src.core.sky_recipe import needs, recipe

        need = needs(recipe(color=s.color, remove_labels=s.remove_labels, sam3_sky=s.sam3_sky,
                            outside_trees=s.outside_trees))
        if need["sam3"]:
            device = _device(parser, args, sam3=True, need=need["gpu_gb"])
        else:
            device = _device(parser, args, sam3=False, need=need["gpu_gb"]) if need["sam2"] else "cpu"
        if s.color is not None and device == "cpu":
            print("SAM2 on the CPU: about 10x slower than the GPU (some 15 s a 3840² frame)")
        if not args.model.is_file():
            parser.error(f"sky model not found: {args.model} (download skyseg.onnx from "
                         "https://huggingface.co/JianyuanWang/skyseg into checkpoints/sky/)")
        report = sky_folder(
            args.images, args.out, recursive=args.recursive, names=args.names, invert=args.invert,
            threshold=s.threshold, grow=s.grow, top_only=s.top_only, refine=s.refine,
            edges=s.edges, max_side=s.max_side, model_path=args.model, existing=existing, color=s.color,
            tree_tips=s.tree_tips, auto_blue=s.auto_blue, auto_rules=s.auto_rules, remove_labels=s.remove_labels,
            remove_threshold=s.remove_threshold, sam3_model=args.sam3_model, device=device,
            sam3_sky=s.sam3_sky, sam3_sky_threshold=s.sam3_sky_threshold, floaters=s.floaters,
            outside_trees=s.outside_trees, wires=s.wires, workers=args.workers, model_input=s.model_input,
        )
    elif args.command == "lens":
        c, _ = _settings(parser, args, "lens")
        circle = None if c.radius is None else {"radius": c.radius, "cx": c.cx, "cy": c.cy}
        report = lens_folder(
            args.images, args.out, recursive=args.recursive, names=args.names, invert=args.invert,
            margin=c.margin, circle=circle, samples=c.samples, and_with=args.and_with, existing=existing,
        )
    elif args.command == "person":
        p, _ = _settings(parser, args, "person")
        if args.union and p.keyframes < 2:
            parser.error("--union needs --keyframes N (N > 1)")
        device = _device(parser, args)
        report = person_folder(
            args.images, args.out, recursive=args.recursive, names=args.names, invert=args.invert,
            labels=p.labels, attach=p.attach, threshold=p.threshold, grow=p.grow, max_side=p.max_side,
            touch=p.touch, model=args.sam3_model, device=device, and_with=args.and_with, existing=existing,
            keyframes=p.keyframes, split=args.split, hands=_hands(args.hands) if args.split else (),
            union=p.union, bottom=p.bottom, nadir=p.nadir, seam=p.seam, nadir_fov=p.nadir_fov, stick=p.stick,
        )
    elif args.command == "motion":
        for d in (args.people, args.sparse) + ((args.keep,) if args.keep else ()):
            if not d.is_dir():
                parser.error(f"not a folder: {d}")
        if args.people.resolve() == args.out.resolve():
            parser.error("--people and --out must be different folders")
        report = motion_folder(args.images, args.out, args.people, args.sparse, keep=args.keep,
                               recursive=args.recursive, names=args.names, invert=args.invert, existing=existing,
                               judge_all=args.judge_all)
    elif args.command == "run":
        jobs = _run_jobs(parser, args)
        presets = [pr for _, _, pr in jobs]
        sam3 = any(pr.person is not None or (pr.sky is not None and (pr.sky.remove_labels or pr.sky.sam3_sky > 0
                                                                     or pr.sky.outside_trees > 0)) for pr in presets)
        sam2 = any(pr.sky is not None and pr.sky.color is not None for pr in presets)  # SAM2 after By Color (p111)
        device = "cpu"
        if args.recompose:
            pass  # no SAM step runs
        elif sam3:
            device = _device(parser, args)
        elif sam2:
            device = _device(parser, args, sam3=False, need=SKY_GPU_NEEDED)
        if args.cpu and not args.recompose and (sam2 or any(pr.person is not None for pr in presets)):
            print("On the CPU: much slower than the GPU (the sky's SAM2 about 10x, SAM3 more)")
        if any(pr.sky is not None for pr in presets) and not args.recompose and not args.sky_model.is_file():
            parser.error(f"sky model not found: {args.sky_model}")
        for n, (_, out, pr) in enumerate(jobs, 1):  # every dataset checked before any runs
            try:
                run_check(pr, out, existing, args.recompose)
            except SystemExit as e:
                raise SystemExit(f"{e}" if args.jobs is None else f"Dataset {n} of {len(jobs)} ({out}): {e}")
        kw = dict(recursive=args.recursive, names=args.names, existing=existing, sam3_model=args.sam3_model,
                  sky_model=args.sky_model, device=device, recompose=args.recompose)
        if args.jobs is None:
            report = run_folder(args.images, args.out, presets[0], **kw)
        else:
            t = time.time()
            with _models(device, args.sam3_model) as models:
                runs = []
                for n, (images, out, pr) in enumerate(jobs, 1):  # SAM3 for every dataset first (p247)
                    print(f"=== dataset {n} of {len(jobs)}, SAM3: {images} -> {out}")
                    runs.append(run_steps(images, out, pr, models=models, **kw))
                    next(runs[-1])
                for n, ((images, out, _), g) in enumerate(zip(jobs, runs), 1):  # then the people (p248)
                    print(f"=== dataset {n} of {len(jobs)}, people: {images} -> {out}")
                    next(g)
                reports = []
                for n, ((images, out, _), g) in enumerate(zip(jobs, runs), 1):  # the sky's long part last
                    print(f"=== dataset {n} of {len(jobs)}, sky: {images} -> {out}")
                    reports.append(_resume(g))
            report = {"command": "run", "version": app_version(), "jobs": reports,
                      "written": sum(r["written"] for r in reports),
                      "skipped_existing": sum(r["skipped_existing"] for r in reports),
                      "failed": [dict(f, dataset=n) for n, r in enumerate(reports, 1) for f in r["failed"]],
                      "seconds": round(time.time() - t, 1), "models": dict(models.loads)}
    else:
        return 2
    where = args.out if getattr(args, "jobs", None) is None else f"{len(report['jobs'])} dataset(s)"
    print(f"{report['written']} mask(s) written to {where}, {report['skipped_existing']} left as they were, "
          f"{len(report['failed'])} failed, {report['seconds']} s")
    for f in report["failed"]:
        print(f"  failed: {f['image']}: {f['error']}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
