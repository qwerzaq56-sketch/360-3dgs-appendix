"""Autosave / load of a Project next to the image folder, and Final Mask export.

Layout, for an image folder ``data/images``::

    data/images.sms/project.json          objects, names, prompts, statuses
    data/images.sms/objects/<id>/<image file name>.png
                                             each Object's current mask (working res)
    data/images_masks/<stem>.png          exported Final Masks (original res)

The sidecar sits *beside* the image folder, not inside it, because COLMAP and
most 3DGS loaders scan the image folder recursively and would pick the PNGs up
as images.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.engine.imageio import key_stem, read_rgb
from src.core.sky_edges import sky_edges
from src.core.special import LABELS, SKY, Special
from src.core.project import (EditLayer, FrameState, FrameStatus, MaskBar, MaskObject, Origin, Point, Project,
                              PromptLayer, Source, Variant, blend, freeze, union)

FORMAT_VERSION = 1


def sidecar_dir(image_dir: Path) -> Path:
    """``<folder>.sms`` beside the image folder; for a COLMAP scene's ``images/``, beside the
    scene (``<scene>.sms``) so trainers reading the scene never see it. A project already
    saved at the old place (inside the scene) keeps being used."""
    from src.core.rig import rig_root

    old = image_dir.parent / f"{image_dir.name}.sms"
    root = scene_root(image_dir) or rig_root(image_dir)  # a rig's images/ without a model too (06 2.1)
    if root is None or root == image_dir:
        return old
    new = root.parent / f"{root.name}.sms"
    return old if old.is_dir() and not new.exists() else new


def scene_root(image_dir: Path):
    from src.core.colmap import scene_root as find  # late: colmap imports imageio only

    return find(image_dir)


def default_export_dir(image_dir: Path) -> Path:
    return image_dir.parent / f"{image_dir.name}_masks"


def _write_png(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255 if mask.dtype == np.bool_ else mask)
    if not ok:
        raise IOError(f"PNG encode failed for {path}")
    buf.tofile(str(path))  # tofile handles non-ASCII Windows paths; cv2.imwrite does not


def _status(fj: dict, batch: bool) -> FrameStatus:
    """A saved frame's status: ◆ from "detected" (p178); a SAM3 batch Object's frame saved before p178 as ✓ with
    no propagation run on it was found by SAM3, not propagated."""
    if fj.get("detected"):
        return FrameStatus.DETECTED
    st = FrameStatus(fj.get("status", "manual"))
    if batch and st == FrameStatus.PROPAGATED and not fj.get("origin") and not fj.get("note"):
        return FrameStatus.DETECTED
    return st


def _origin(data) -> Optional[Origin]:
    """A frame's saved propagation origin (p152); None when missing or unreadable."""
    if not isinstance(data, dict):
        return None
    try:
        return Origin(int(data["run"]), str(data["ref"]), bool(data["forward"]), int(data["step"]))
    except (KeyError, TypeError, ValueError):
        return None


def _read_png(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


@dataclass
class SaveJob:
    """The file work of one save, prepared on the UI thread and safe to run on another.

    Masks are immutable arrays, so the job can hold references to them while the
    user keeps editing.
    """

    writes: List[Tuple[Path, np.ndarray]] = field(default_factory=list)
    deletes: List[Path] = field(default_factory=list)
    dirs_to_remove: List[Path] = field(default_factory=list)
    json_path: Optional[Path] = None
    json_text: str = ""
    revision: int = -1
    written_keys: List[Tuple[int, str]] = field(default_factory=list)

    def run(self) -> None:
        for path, m in self.writes:
            _write_png(path, m)
        for p in self.deletes:
            if p.exists():
                p.unlink()
        for d in self.dirs_to_remove:
            shutil.rmtree(d, ignore_errors=True)
        if self.json_path is not None:
            _atomic_write_text(self.json_path, self.json_text)


class ProjectStore:
    """Saves a Project incrementally: only masks whose array changed are rewritten."""

    def __init__(self, image_dir: Path, max_side: int):
        self.image_dir = image_dir
        self.root = sidecar_dir(image_dir)
        self.max_side = max_side
        self.dropped_flipped: List[Tuple[str, int]] = []  # p296: (bar, Object id) of an old ⇆, set by load()
        # (obj_id, key) -> the mask array last written for it. Masks are immutable, so
        # an identity check tells whether it changed. Holding the reference (not id())
        # keeps a freed array's id from being reused by a different mask.
        self._written: Dict[Tuple[int, str], np.ndarray] = {}
        self._saved_revision = -1

    def mask_path(self, obj_id: int, key: str) -> Path:
        return self.root / "objects" / str(obj_id) / f"{key}.png"

    def is_saved(self, project: Project) -> bool:
        """True when *project* has no changes since the last save/load."""
        return project.revision == self._saved_revision

    def exists(self) -> bool:
        return (self.root / "project.json").is_file()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(self, project: Project, force: bool = False) -> bool:
        """Write changes since the last save. Returns True if anything was written."""
        job = self.prepare(project, force)
        if job is None:
            return False
        try:
            job.run()
        except Exception:
            self.failed(job)
            raise
        return True

    def failed(self, job: SaveJob) -> None:
        """A prepared job did not finish: make the next save write its masks again."""
        for k in job.written_keys:
            self._written.pop(k, None)
        self._saved_revision = -1

    def prepare(self, project: Project, force: bool = False) -> Optional[SaveJob]:
        """Collect what a save must write (None when nothing changed); ``run()`` writes it.

        The store records the job as saved right away, so preparing the next one
        while this runs only picks up later changes.
        """
        if not force and project.revision == self._saved_revision:
            return None
        job = SaveJob(revision=project.revision)
        live: Dict[Tuple[int, str], np.ndarray] = {}
        objects_json = []
        for o in project.objects:
            frames_json = {}
            for key, fs in o.frames.items():
                # The main PNG is the prompt-based mask; an edit layer is stored beside it
                # as <key>.add.png / <key>.sub.png so it can still be deleted after a reload.
                m = fs.prompt_mask
                if m is not None:
                    live[(o.id, key)] = m
                if fs.edit is not None:
                    live[(o.id, key + ".add")] = fs.edit.add
                    live[(o.id, key + ".sub")] = fs.edit.sub
                for n, ly in enumerate(fs.layers, 1):  # point layers: <key>.L1.png ...
                    if ly.mask is not None:
                        live[(o.id, f"{key}.L{n}")] = ly.mask
                sel = fs.variants[min(fs.selected, len(fs.variants) - 1)] if fs.variants else None
                frames_json[key] = {
                    "points": [[p.x, p.y, 1 if p.positive else 0] for p in fs.points],
                    "box": list(fs.box) if fs.box else None,
                    # p178: ◆ saved as "manual" + "detected", so an older version reads it as ★
                    "status": (FrameStatus.MANUAL if fs.status == FrameStatus.DETECTED else fs.status).value,
                    **({"detected": True} if fs.status == FrameStatus.DETECTED else {}),
                    **({"note": fs.note} if fs.note else {}),
                    **({"origin": {"run": fs.origin.run, "ref": fs.origin.ref, "forward": fs.origin.forward,
                                   "step": fs.origin.step}} if fs.origin is not None else {}),
                    "score": sel.score if sel else None,
                    "has_mask": m is not None,
                    "edit": fs.edit is not None,
                    # p191: layers stack in order; without this flag (older files) adds went first, then takes
                    **({"stack": 1} if fs.layers else {}),
                    "layers": [
                        {"points": [[p.x, p.y, 1 if p.positive else 0] for p in ly.points],
                         "box": list(ly.box) if ly.box else None, "subtract": ly.subtract,
                         "has_mask": ly.mask is not None, **({"name": ly.name} if ly.name else {}),
                         **({"grow": ly.grow} if ly.grow else {}), **({"hidden": True} if ly.hidden else {})}
                        for ly in fs.layers
                    ],
                }
            objects_json.append(
                {
                    "id": o.id,
                    "name": o.name,
                    "source": o.source.value,
                    "color": list(o.color),
                    "included": o.included,
                    "locked": o.locked,
                    "special": o.special.to_json() if o.special is not None else None,
                    **({"folder": o.folder, "folder_black": o.folder_black} if o.folder else {}),
                    "frames": frames_json,
                }
            )

        for (oid, key), m in live.items():
            if force or self._written.get((oid, key)) is not m:
                job.writes.append((self.mask_path(oid, key), m))
                job.written_keys.append((oid, key))
                self._written[(oid, key)] = m
        for gone in [k for k in self._written if k not in live]:
            job.deletes.append(self.mask_path(*gone))
            del self._written[gone]
        live_ids = {str(o.id) for o in project.objects}
        obj_root = self.root / "objects"
        if obj_root.is_dir():
            job.dirs_to_remove = [d for d in obj_root.iterdir() if d.is_dir() and d.name not in live_ids]

        doc = {
            "version": FORMAT_VERSION,
            "image_dir": str(self.image_dir),
            "max_side": self.max_side,
            "next_id": project.next_id,
            "label_counts": project.label_counts,
            "mask_sets": {k: list(v) for k, v in project.mask_sets.items()},
            "mask_bars": [{"name": b.name, "ids": None if b.ids is None else list(b.ids), "invert": b.invert,
                           "on": b.on, "off": list(b.off), "out": list(b.out),
                           **({"path": b.path} if b.path else {}), **({"sub": list(b.sub)} if b.sub else {})}
                          for b in project.mask_bars],
            "folder_groups": 1,  # p256: 📁 Objects are in their folder's group (older files: moved there on load)
            "excluded": sorted(project.excluded),
            "objects": objects_json,
        }
        job.json_path = self.root / "project.json"
        job.json_text = json.dumps(doc, indent=1, ensure_ascii=False)
        self._saved_revision = project.revision
        return job

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(self, image_keys: List[str]) -> Project:
        """Load the sidecar project (or return an empty one)."""
        project = Project(image_keys)
        if not self.exists():
            return project
        doc = json.loads((self.root / "project.json").read_text(encoding="utf-8"))
        self.max_side = int(doc.get("max_side", self.max_side))
        project.next_id = int(doc.get("next_id", 1))
        project.label_counts = {k: int(v) for k, v in doc.get("label_counts", {}).items()}
        project.mask_sets = {k: tuple(int(i) for i in v) for k, v in doc.get("mask_sets", {}).items()}
        # p296: ⇆ (an Object taken the other way round in one bar) is gone: dropped, said once on open
        self.dropped_flipped = [(str(b.get("name", "")) or "masks", int(i))
                                for b in doc.get("mask_bars", []) for i in b.get("flipped", ())]
        project.mask_bars = tuple(
            MaskBar(str(b.get("name", "")), None if b.get("ids") is None else tuple(int(i) for i in b["ids"]),
                    None if b.get("invert") is None else bool(b["invert"]),
                    bool(b.get("on", True)),
                    tuple(int(i) for i in b.get("off", ())), tuple(int(i) for i in b.get("out", ())),
                    str(b.get("path", "")), tuple(int(i) for i in b.get("sub", ())))
            for b in doc.get("mask_bars", []))
        project.excluded = frozenset(k for k in doc.get("excluded", []) if k in set(project.image_keys))
        known = set(image_keys)
        for oj in doc.get("objects", []):
            oid = int(oj["id"])
            batch = oj.get("source") == Source.SAM3_BATCH.value
            frames: Dict[str, FrameState] = {}
            for key, fj in oj.get("frames", {}).items():
                if key not in known:
                    continue  # image was removed from the folder
                mask = None
                if fj.get("has_mask"):
                    raw = _read_png(self.mask_path(oid, key))
                    if raw is not None:
                        mask = freeze(raw)
                        self._written[(oid, key)] = mask
                edit = None
                if fj.get("edit"):
                    parts = []
                    for suffix in (".add", ".sub"):
                        raw = _read_png(self.mask_path(oid, key + suffix))
                        parts.append(freeze(raw) if raw is not None else None)
                        if raw is not None:
                            self._written[(oid, key + suffix)] = parts[-1]
                    if all(p is not None for p in parts):
                        edit = EditLayer(parts[0], parts[1])
                points = tuple(Point(float(x), float(y), bool(pos)) for x, y, pos in fj.get("points", []))
                box = tuple(fj["box"]) if fj.get("box") else None
                variants = (Variant(mask, float(fj.get("score") or 1.0)),) if mask is not None else ()
                layers = []
                for n, lj in enumerate(fj.get("layers") or [], 1):
                    lm = None
                    if lj.get("has_mask"):
                        raw = _read_png(self.mask_path(oid, f"{key}.L{n}"))
                        if raw is not None:
                            lm = freeze(raw)
                            self._written[(oid, f"{key}.L{n}")] = lm
                    layers.append(PromptLayer(
                        points=tuple(Point(float(x), float(y), bool(pos)) for x, y, pos in lj.get("points", [])),
                        box=tuple(lj["box"]) if lj.get("box") else None,
                        subtract=bool(lj.get("subtract", False)), mask=lm, name=str(lj.get("name", "")),
                        grow=int(lj.get("grow", 0)), hidden=bool(lj.get("hidden", False))))
                if not fj.get("stack"):  # saved before p191: every add, then every take-out (the same result)
                    layers.sort(key=lambda ly: ly.subtract)
                frames[key] = FrameState(
                    points=points,
                    box=box,
                    base_mask=mask,
                    variants=variants,
                    status=_status(fj, batch),
                    edit=edit,
                    layers=tuple(layers),
                    note=fj.get("note", ""),
                    origin=_origin(fj.get("origin")),
                )
            project.objects.append(
                MaskObject(
                    id=oid,
                    name=oj["name"],
                    source=Source(oj.get("source", Source.SAM2_POINT.value)),
                    color=tuple(oj.get("color", (230, 25, 75))),
                    included=bool(oj.get("included", True)),
                    frames=frames,
                    locked=bool(oj.get("locked", False)),
                    special=Special.from_json(oj.get("special")),
                    folder=str(oj.get("folder", "")),
                    folder_black=bool(oj.get("folder_black", False)),
                )
            )
        if not doc.get("folder_groups"):
            project.adopt_folders()
        project.fold_base_folder()  # p260: saved with a 📁 masks group beside masks
        self._saved_revision = project.revision
        return project


# ----------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------


@dataclass
class ExportOptions:
    out_dir: Path
    name_pattern: str = "{stem}.png"  # or "{name}.png" (COLMAP style: image.jpg.png)
    invert: bool = False  # True: object = black, background = white (keep-mask convention)
    include_empty: bool = False  # also write masks for images with no object
    backup: bool = False  # files whose pixels change are moved to <folder>_backup_<time>/ first (p293: off by default)
    object_ids: Optional[List[int]] = None  # a mask set's Objects; None = the Final Mask (the checked ones)
    sky_edges: bool = False  # Sky Objects' edges decided again on the full-resolution image (src/core/sky_edges.py)
    subtract: List[int] = field(default_factory=list)  # G2: of those, the ones blended Subtract (MaskBar.sub)


NAME_STYLES = ("{stem}.png", "{name}.png")  # a.png, a.jpg.png: the two ways a mask pairs with a.jpg


def mask_files(out_dir: Path, keys: Sequence[str]) -> List[Path]:
    """The mask files in *out_dir* for *keys*, in either naming (a.png, a.jpg.png)."""
    out = []
    for k in keys:
        for style in NAME_STYLES:
            p = out_dir / style.format(stem=key_stem(k), name=k)
            if p.is_file() and p not in out:
                out.append(p)
    return out


def existing_style(out_dir: Path, keys: Sequence[str]) -> Optional[str]:
    """How the masks already in *out_dir* are named ("{stem}.png" or "{name}.png"); None: none there, or a tie."""
    counts = {style: sum(1 for k in keys if (out_dir / style.format(stem=key_stem(k), name=k)).is_file())
              for style in NAME_STYLES}
    a, b = counts[NAME_STYLES[0]], counts[NAME_STYLES[1]]
    return None if a == b else NAME_STYLES[0] if a > b else NAME_STYLES[1]


class Backup:
    """``<out_dir>_backup_<time>/``, made at the first file moved into it (p293: none when nothing changes),
    sub-folders kept (cam0/, cam1/ hold the same names)."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.folder: Optional[Path] = None

    def move(self, p: Path) -> None:
        if self.folder is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.folder = self.out_dir.parent / f"{self.out_dir.name}_backup_{stamp}"
            n = 1
            while self.folder.exists():
                n += 1
                self.folder = self.out_dir.parent / f"{self.out_dir.name}_backup_{stamp}-{n}"
        dest = self.folder / p.relative_to(self.out_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest))


def export_names(project: Project, options: "ExportOptions", keys: Optional[List[str]] = None) -> List[str]:
    """The file names an export writes, in order."""
    if keys is None:
        keys = (list(project.image_keys) if options.include_empty
                else project.keys_with_masks(ids=options.object_ids))
    return [options.name_pattern.format(stem=key_stem(k), name=k) for k in keys]


@dataclass
class ExportCheck:
    """What an export would write, and what may be wrong (checked before Export)."""

    images: int = 0
    with_mask: List[str] = field(default_factory=list)  # a non-empty Final Mask
    without_mask: List[str] = field(default_factory=list)  # no checked Object has a mask here
    empty: List[str] = field(default_factory=list)  # masks exist, but the Final Mask has no pixel
    warning: List[str] = field(default_factory=list)  # a checked Object's mask here is ⚠ / ✕
    clashes: List[List[str]] = field(default_factory=list)  # images that would write the same file

    @property
    def problems(self) -> List[str]:
        """Every image worth a look, in sequence order."""
        bad = set(self.without_mask) | set(self.empty) | set(self.warning) | {k for c in self.clashes for k in c}
        return [k for k in self.keys if k in bad]

    keys: List[str] = field(default_factory=list, repr=False)  # every image, in sequence order


def is_sky(o: MaskObject) -> bool:
    """A Sky special Object, or one applied from it (still named "Sky …")."""
    if o.special is not None:
        return o.special.kind == SKY
    return o.source == Source.SPECIAL and o.name.startswith(LABELS[SKY])


def has_sky(project: Project, ids: Optional[List[int]] = None) -> bool:
    use = project.members(ids)
    return any(use(o) and is_sky(o) for o in project.objects)


def full_mask(project: Project, key: str, original_size: Callable[[str], Tuple[int, int]],
              ids: Optional[List[int]] = None,
              image: Optional[Callable[[str], np.ndarray]] = None,
              finished: Optional[Callable[[str, MaskObject], Optional[np.ndarray]]] = None,
              subtract: Sequence[int] = ()) -> Optional[np.ndarray]:
    """The Final Mask (*ids*: a mask set's) of *key* at the image's original resolution (bool); None = no mask.

    *image*: key -> the full-resolution RGB image; given, the Sky Objects' edges are decided again on it
    (:func:`sky_edges`) instead of being scaled up, the other Objects are scaled up as always.
    *finished*: (key, Object) -> a Sky Object's finished mask, already at the original resolution
    (``Session.finished_sky_full``), used as it is; None for the others.
    *subtract*: see Project.final_mask (G2)."""
    h0, w0 = original_size(key)
    if set(subtract) & set(project.ordered(ids)):
        return blend(project.ordered(ids), set(subtract),
                     lambda run: full_mask(project, key, original_size, run, image, finished))

    def up(m: np.ndarray) -> np.ndarray:
        if m.shape != (h0, w0):
            m = cv2.resize(m.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        return m

    use = project.members(ids)
    done = {}
    if finished is not None:
        for o in project.objects:
            if use(o) and is_sky(o) and (f := finished(key, o)) is not None:
                done[o.id] = up(f)
    objects = [o for o in project.objects if use(o) and o.id not in done]
    sky = union(o.mask(key) for o in objects if is_sky(o)) if image is not None else None
    if sky is None or not sky.any():
        m = union(o.mask(key) for o in objects)
        out = None if m is None else up(m)
    else:
        rgb = image(key)
        out = sky_edges(sky, rgb) if rgb.shape[:2] == (h0, w0) else up(sky)
        rest = union(o.mask(key) for o in objects if not is_sky(o))
        if rest is not None:
            out = out | up(rest)
    for f in done.values():
        out = f if out is None else out | f
    return out


def export_one_mask(project: Project, key: str, original_size: Callable[[str], Tuple[int, int]], out: Path,
                    ids: Optional[List[int]] = None, invert: bool = False,
                    image: Optional[Callable[[str], np.ndarray]] = None,
                    finished: Optional[Callable[[str, MaskObject], Optional[np.ndarray]]] = None) -> bool:
    """One image's mask to *out* at its original resolution (p104): the Final Mask, or (*ids*) just those
    Objects'. White = the mask (*invert*: black). Returns False when it is empty (an all-background PNG is
    still written, so the file always matches the image)."""
    m = full_mask(project, key, original_size, ids, image, finished)
    if m is None:
        h0, w0 = original_size(key)
        m = np.zeros((h0, w0), bool)
    full = m.astype(np.uint8) * 255
    _write_png(out, 255 - full if invert else full)
    return bool(m.any())


def check_export(project: Project, name_pattern: str = "{stem}.png", ids: Optional[List[int]] = None,
                 subtract: Sequence[int] = ()) -> ExportCheck:
    """Count the images with / without a Final Mask (*ids*: a mask set's), empty
    masks, ⚠ / ✕ frames and file name clashes."""
    keys = list(project.image_keys)
    c = ExportCheck(images=len(keys), keys=keys)
    bad_status = (FrameStatus.WARNING, FrameStatus.FAILED)
    use = project.members(ids)
    for key in keys:
        m = project.final_mask(key, ids, subtract)
        if m is None:
            c.without_mask.append(key)
        elif not m.any():
            c.empty.append(key)
        else:
            c.with_mask.append(key)
        if any(
            use(o) and (fs := o.frames.get(key)) is not None and fs.mask is not None and fs.status in bad_status
            for o in project.objects
        ):
            c.warning.append(key)
    names: Dict[str, List[str]] = {}
    for key in keys:
        names.setdefault(name_pattern.format(stem=key_stem(key), name=key).lower(), []).append(key)
    c.clashes = [ks for ks in names.values() if len(ks) > 1]
    return c


def export_final_masks(
    project: Project,
    image_dir: Path,
    original_size: Callable[[str], Tuple[int, int]],
    options: ExportOptions,
    keys: Optional[List[str]] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    finished: Optional[Callable[[str, MaskObject], Optional[np.ndarray]]] = None,
) -> List[Path]:
    """Write each image's Final Mask at its original resolution (*finished*: see :func:`full_mask`). Returns
    written paths."""
    if keys is None:
        keys = (list(project.image_keys) if options.include_empty
                else project.keys_with_masks(ids=options.object_ids))
    backup = Backup(options.out_dir)
    wanted = {options.out_dir / n for n in export_names(project, options, keys)}
    for p in mask_files(options.out_dir, keys):  # the other naming: a trainer might read that stale one
        if p not in wanted:
            backup.move(p)
    written = []
    image = (lambda k: read_rgb(image_dir / k)) if options.sky_edges else None
    for i, key in enumerate(keys):
        h0, w0 = original_size(key)
        m = full_mask(project, key, original_size, options.object_ids, image, finished, options.subtract)
        if m is None:
            if not options.include_empty:
                continue
            full = np.zeros((h0, w0), dtype=np.uint8)
        else:
            full = m.astype(np.uint8) * 255
        if options.invert:
            full = 255 - full
        stem = key_stem(key)
        out = options.out_dir / options.name_pattern.format(stem=stem, name=key)
        if options.backup and out.is_file():  # p293: only a file whose pixels change
            old = _read_png(out)
            if old is None or old.shape != full.shape or not np.array_equal(old, full):
                backup.move(out)
        _write_png(out, full)
        written.append(out)
        if progress:
            progress(i + 1, len(keys))
    return written


# ----------------------------------------------------------------------
# What the last export wrote (p237): only the frames changed since then
# ----------------------------------------------------------------------

EXPORT_RECORD = "exports.json"  # in the sidecar: {out folder: {file name: {"fp", "size", "mtime"}}}


def export_fingerprint(project: Project, key: str, options: ExportOptions,
                       extra: Optional[Callable[[str, MaskObject], str]] = None) -> str:
    """What *key*'s file in an export with *options* is made from, as a short hash: the options, and each Object
    that goes in (id, way round, special settings, its working mask). *extra*: (key, Object) -> more of it (a Sky
    Object's finished mask, kept outside the project). Equal prints: the same file, no need to write it again."""
    h = hashlib.blake2b(digest_size=16)
    ids = options.object_ids
    # not include_empty: it says which files get written, not what one holds
    # [] and False where ⇆ was (p297): the same prints as before, so no file is written again for it
    h.update(json.dumps([options.name_pattern, options.invert, ids, [], options.sky_edges]).encode())
    if options.subtract:  # G2: Subtract is taken out of what is above it, so the order counts too
        h.update(json.dumps([sorted(options.subtract), project.ordered(ids)]).encode())
    use = project.members(ids)
    for o in project.objects:
        if not use(o):
            continue
        sp = o.special
        h.update(json.dumps([o.id, False, None if sp is None else
                             [sp.kind, [list(p) for p in sp.params], sp.finish, key in sp.keys]]).encode())
        m = o.mask(key)
        if m is None:
            h.update(b"-")
        else:
            h.update(repr(m.shape).encode())
            h.update(np.packbits(m).tobytes())
        if extra is not None:
            h.update(extra(key, o).encode())
    return h.hexdigest()


def _record_path(sidecar: Path) -> Path:
    return sidecar / EXPORT_RECORD


def _folder_id(out_dir: Path) -> str:
    return os.path.normcase(str(Path(out_dir).resolve()))


def read_export_record(sidecar: Path, out_dir: Path) -> Optional[Dict[str, dict]]:
    """What the last export into *out_dir* wrote ({file name: {"fp", "size", "mtime"}}); None: none recorded."""
    try:
        doc = json.loads(_record_path(sidecar).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rec = doc.get(_folder_id(out_dir)) if isinstance(doc, dict) else None
    return rec if isinstance(rec, dict) else None


def changed_keys(options: ExportOptions, keys: Sequence[str], record: Dict[str, dict],
                 prints: Dict[str, str]) -> List[str]:
    """The *keys* (*prints*: their export_fingerprint) whose file in options.out_dir is not what the last export
    wrote: never written, made from something else now, or changed / gone on disk since."""
    out = []
    for k in keys:
        name = options.name_pattern.format(stem=key_stem(k), name=k)
        r = record.get(name)
        if not isinstance(r, dict) or r.get("fp") != prints[k]:
            out.append(k)
            continue
        try:
            st = (options.out_dir / name).stat()
        except OSError:
            out.append(k)
            continue
        if st.st_size != r.get("size") or st.st_mtime_ns != r.get("mtime"):
            out.append(k)
    return out


def write_export_record(sidecar: Path, out_dir: Path, written: Dict[str, str], replace: bool) -> None:
    """Keep what an export wrote into *out_dir* ({file name: fingerprint}); *replace*: a whole export (the old
    entries go), else added to them."""
    path = _record_path(sidecar)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc = doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        doc = {}
    fid = _folder_id(out_dir)
    rec = {} if replace or not isinstance(doc.get(fid), dict) else doc[fid]
    for name, fp in written.items():
        try:
            st = (Path(out_dir) / name).stat()
        except OSError:
            continue
        rec[name] = {"fp": fp, "size": st.st_size, "mtime": st.st_mtime_ns}
    doc[fid] = rec
    _atomic_write_text(path, json.dumps(doc, indent=1, sort_keys=True))
