"""Qt-free data model: Objects, their per-image frames, Variants, and undo/redo.

Masks are ``bool`` arrays at the image's *working* resolution. They are treated
as immutable: an edit always builds a new array and a new ``FrameState``. That
lets an undo snapshot hold plain references instead of copies, so undoing a
propagation over hundreds of frames costs no extra memory.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.core.refine import grow_mask, shrink_mask
from src.core.special import Special

Box = Tuple[float, float, float, float]  # x0, y0, x1, y1 in working-resolution pixels

PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (220, 190, 255),
    (170, 110, 40),
)


class Source(str, Enum):
    """How an Object was created."""

    SAM3_DETECTION = "SAM3_DETECTION"
    SAM3_BATCH = "SAM3_BATCH"  # one Object per label from a multi-image text prompt run
    SAM2_POINT = "SAM2_POINT"
    SAM2_BOX = "SAM2_BOX"
    MERGED = "MERGED"
    DUPLICATE = "DUPLICATE"
    IMPORTED = "IMPORTED"  # read from a mask folder (a COLMAP scene's masks/)
    SPECIAL = "SPECIAL"  # made from settings (sky, lens edge: src/core/special.py)


class FrameStatus(str, Enum):
    """Where a frame's mask came from / how trustworthy it is."""

    MANUAL = "manual"  # made or edited by the user on this image
    PROPAGATED = "propagated"
    WARNING = "warning"  # propagated, but looks suspicious
    FAILED = "failed"  # propagation produced an empty mask
    IMPORTED = "imported"  # read from a mask folder as it was: not edited here, not propagated (U2, p134)
    # p178: found by SAM3 (a text prompt here, a batch run, or a batch report's SAM3 / keyframe frame), not edited
    # since: an edit makes it MANUAL. A propagation anchor like MANUAL; saved as "manual" + "detected" (storage)
    DETECTED = "detected"


def freeze(mask: np.ndarray) -> np.ndarray:
    """Return *mask* as a read-only ``bool`` array (copying only when needed)."""
    arr = mask if mask.dtype == np.bool_ else mask > (127 if mask.dtype == np.uint8 else 0)
    if arr.flags.writeable:
        arr = arr.copy() if arr is mask else arr
        arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class Point:
    """A SAM2 prompt point in working-resolution pixels."""

    x: float
    y: float
    positive: bool = True


@dataclass(frozen=True)
class Variant:
    """One mask candidate for an Object on one image."""

    mask: np.ndarray
    score: float = 1.0
    logits: Optional[np.ndarray] = None  # SAM2 low-res logits (1, 256, 256), if any

    @property
    def area(self) -> int:
        return int(self.mask.sum())


@dataclass(frozen=True)
class EditLayer:
    """Hand edits kept apart from the prompt-based mask (brush strokes, hole filling).

    Stored as a difference: ``add`` pixels are forced on, ``sub`` pixels forced
    off, on top of whatever the prompts produce. Deleting the layer therefore
    returns exactly to the prompt-based mask, and re-running SAM2 after a new
    point keeps the hand edits on top.
    """

    add: np.ndarray
    sub: np.ndarray

    @property
    def added(self) -> int:
        return int(self.add.sum())

    @property
    def removed(self) -> int:
        return int(self.sub.sum())

    @staticmethod
    def between(prompt: Optional[np.ndarray], target: np.ndarray) -> Optional["EditLayer"]:
        """The layer that turns *prompt* into *target* (None when they are equal)."""
        t = target.astype(bool)
        p = prompt if prompt is not None and prompt.shape == t.shape else np.zeros(t.shape, bool)
        add, sub = t & ~p, p & ~t
        if not add.any() and not sub.any():
            return None
        return EditLayer(freeze(add), freeze(sub))


@dataclass(frozen=True)
class PromptLayer:
    """Points / a box of their own on top of an Object's mask (docs/specs/10-prompt-layers.md):
    SAM2's piece from these prompts alone (no seed), added to the mask or (*subtract*) taken out."""

    points: Tuple[Point, ...] = ()
    box: Optional[Box] = None
    subtract: bool = False
    mask: Optional[np.ndarray] = None  # the picked piece (what is added / subtracted, saved)
    name: str = ""  # the user's name for it; empty: "Layer n" (p165)
    # SAM2's candidates for these prompts, best first, and the picked one (p171); not saved:
    # a loaded layer has none until its prompts change
    variants: Tuple[Variant, ...] = ()
    selected: int = 0
    grow: int = 0  # p210: its piece grown by this many px (negative: shrunk), saved
    hidden: bool = False  # p210: 👁 off, its piece left out of the mask (kept, saved)

    @property
    def has_prompts(self) -> bool:
        return bool(self.points) or self.box is not None

    @cached_property
    def piece(self) -> Optional[np.ndarray]:
        """What the layer adds / takes out: its mask grown or shrunk by *grow* (p210)."""
        if self.mask is None or not self.grow:
            return self.mask
        m = grow_mask(self.mask, self.grow) if self.grow > 0 else shrink_mask(self.mask, -self.grow)
        return freeze(m)


@dataclass(frozen=True)
class Origin:
    """Where a mask propagated in the app came from (p152): its run (one per Propagate; Resume goes on with
    it), the reference image, the direction, and how many frames from the reference it is (1 = next to it)."""

    run: int
    ref: str
    forward: bool
    step: int

    def describe(self) -> str:
        way = "forward" if self.forward else "backward"
        return f"propagated from {self.ref.rsplit('.', 1)[0]} {way}, {self.step} away (run {self.run})"


@dataclass(frozen=True)
class FrameState:
    """An Object's prompts and mask candidates on one image.

    ``base_mask`` is a mask that did not come from this frame's prompts (a SAM3
    detection, a propagated, merged or applied-edit mask). SAM2 refinement uses
    it as the starting prior, and it is what the frame shows when there are no
    prompts. ``edit`` is an optional hand-edit layer applied on top.
    """

    points: Tuple[Point, ...] = ()
    box: Optional[Box] = None
    base_mask: Optional[np.ndarray] = None
    variants: Tuple[Variant, ...] = ()
    selected: int = 0
    status: FrameStatus = FrameStatus.MANUAL
    edit: Optional[EditLayer] = None
    layers: Tuple[PromptLayer, ...] = ()  # point layers over the prompt mask (Original)
    note: str = ""  # where an imported mask came from / why it is worth a look (a batch report, p150)
    origin: Optional[Origin] = None  # where a mask propagated here came from (p152)

    @property
    def has_prompts(self) -> bool:
        return bool(self.points) or self.box is not None

    @property
    def prompt_mask(self) -> Optional[np.ndarray]:
        """The mask from prompts alone: the selected Variant, else the base mask."""
        if self.variants:
            return self.variants[min(self.selected, len(self.variants) - 1)].mask
        return self.base_mask

    @cached_property
    def layered_mask(self) -> Optional[np.ndarray]:
        """The prompt mask (Original) with the point layers stacked in order (p191): Layer 1 on the Original,
        Layer 2 on that, ... each adding or taking out its piece, so a layer wins over the ones under it."""
        base = self.prompt_mask
        pieces = [ly.piece for ly in self.layers if ly.mask is not None and not ly.hidden]  # 👁 off: left out
        if not pieces:
            return base
        out = base.copy() if base is not None else np.zeros(pieces[0].shape, bool)
        for ly in (ly for ly in self.layers if ly.mask is not None and not ly.hidden):
            if ly.piece.shape != out.shape:
                continue
            if ly.subtract:
                out &= ~ly.piece
            else:
                out |= ly.piece
        return freeze(out)

    @cached_property
    def mask(self) -> Optional[np.ndarray]:
        """The frame's current mask: the layered mask with the edit layer applied.

        Cached, so repeated reads return the same (immutable) array — the
        autosaver relies on array identity to skip unchanged masks.
        """
        base = self.layered_mask
        if self.edit is None:
            return base
        if base is None:
            return freeze(self.edit.add & ~self.edit.sub)
        return freeze((base | self.edit.add) & ~self.edit.sub)

    @staticmethod
    def from_mask(mask: np.ndarray, score: float = 1.0, status: FrameStatus = FrameStatus.MANUAL,
                  note: str = "", origin: Optional[Origin] = None) -> "FrameState":
        m = freeze(mask)
        return FrameState(base_mask=m, variants=(Variant(m, score),), status=status, note=note, origin=origin)


def _unnoted(frame: FrameState) -> FrameState:
    """A frame edited here (★) drops the imported report's note and its propagation origin: they no longer say
    where the mask came from (and clearing a run leaves it alone)."""
    if frame.status == FrameStatus.MANUAL and (frame.note or frame.origin is not None):
        return dataclasses.replace(frame, note="", origin=None)
    return frame


@dataclass(frozen=True)
class MaskObject:
    """An independent segmentation target, with one FrameState per image key."""

    id: int
    name: str
    source: Source
    color: Tuple[int, int, int]
    included: bool = True  # part of the Final Mask
    frames: Dict[str, FrameState] = field(default_factory=dict)
    locked: bool = False  # 🔒: never deleted (Delete, Merge skip / refuse it)
    special: Optional[Special] = None  # masks made from settings; None once applied (an ordinary Object)
    folder: str = ""  # p250: the mask folder it was loaded from ("" none): Export can write it back there
    folder_black: bool = False  # in that folder black was the object (written back the same way)

    def frame(self, key: str) -> Optional[FrameState]:
        return self.frames.get(key)

    def mask(self, key: str) -> Optional[np.ndarray]:
        fs = self.frames.get(key)
        return fs.mask if fs is not None else None


@dataclass(frozen=True)
class MaskBar:
    """One mask the Export window writes (one folder): its Objects and its colours (plan Export 9).

    ``ids`` None = the checked Objects (the Final Mask). ``invert`` True = Objects black; None = not set yet,
    the trainer preset decides. ``on``: written by the next Export (p297: no ``flipped`` any more, see p296).
    A bar is also a folder group of the Objects panel (p255): ``off`` = its Objects switched off there (kept in
    it, not written); ``out`` (``ids`` None only) = Objects taken out of it (its others are on when included).
    ``path`` (p256): a loaded mask folder's group, written back there (its edited frames) instead of a bar's folder."""

    name: str = ""
    ids: Optional[Tuple[int, ...]] = None
    invert: Optional[bool] = None
    on: bool = True
    off: Tuple[int, ...] = ()
    out: Tuple[int, ...] = ()
    path: str = ""
    sub: Tuple[int, ...] = ()  # G2: its Objects blended Subtract (taken out of those above), the others Add

    @property
    def ids_on(self) -> Optional[Tuple[int, ...]]:
        """The Objects written: *ids* without the switched-off ones (None: the checked Objects)."""
        return None if self.ids is None else tuple(i for i in self.ids if i not in self.off)


@dataclass(frozen=True)
class Detection:
    """A SAM3 text-prompt candidate on one image (not yet an Object)."""

    label: str
    score: float
    mask: np.ndarray
    box: Box


def mask_box(mask: np.ndarray) -> Box:
    """Tight bounding box ``(x0, y0, x1, y1)`` of a mask (zeros if empty)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def union(masks: Iterable[Optional[np.ndarray]]) -> Optional[np.ndarray]:
    """Pixel-wise OR of the non-None masks (None if there are none)."""
    out: Optional[np.ndarray] = None
    for m in masks:
        if m is None:
            continue
        out = m.copy() if out is None else (out | m if out.shape == m.shape else out)
    return freeze(out) if out is not None else None


def blend(order: Sequence[int], sub: set, made) -> Optional[np.ndarray]:
    """G2: *order* top to bottom, each Add one joined, each one in *sub* taken out of what is above it;
    *made*(ids) = those Objects' union (None: nothing)."""
    out, run = None, []
    for oid in list(order) + [None]:
        if oid is not None and oid not in sub:
            run.append(oid)
            continue
        if run:
            m = made(run)
            out = m if out is None else (out | m if m is not None and m.shape == out.shape else out)
            run = []
        if oid is not None and out is not None and (m := made([oid])) is not None and m.shape == out.shape:
            out = out & ~m
    return freeze(out) if out is not None else None


class Project:
    """All Objects of an image sequence plus a snapshot-based undo/redo history.

    Every mutating method records one undo step. ``revision`` increases on each
    change so views and the autosaver can tell when they are stale.
    """

    MAX_HISTORY = 100

    def __init__(self, image_keys: Sequence[str]):
        self.image_keys: List[str] = list(image_keys)
        self.objects: List[MaskObject] = []
        self.next_id: int = 1
        self.label_counts: Dict[str, int] = {}
        # named mask sets for export (docs/specs/06-colmap.md 4): name -> Object ids; the Final Mask is the unnamed one
        self.mask_sets: Dict[str, Tuple[int, ...]] = {}
        # the Export window's masks (plan Export 9); empty = not set up yet (bars_or_default)
        self.mask_bars: Tuple[MaskBar, ...] = ()
        # images left out of a dataset export (docs/specs/07 6); the source scene is never changed
        self.excluded: frozenset = frozenset()
        self.revision: int = 0
        self._undo: List[tuple] = []
        self._redo: List[tuple] = []
        self._dropped = 0  # undo steps dropped off the front (MAX_HISTORY)
        self.actions = 0  # new changes made (undo/redo do not count)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def _state(self) -> tuple:
        # MaskObject is frozen and its frames dict is never mutated in place,
        # so a shallow tuple is a complete snapshot.
        return (tuple(self.objects), self.next_id, dict(self.label_counts), dict(self.mask_sets), self.excluded,
                self.mask_bars)

    def _restore(self, state: tuple) -> None:
        objects, self.next_id, labels, sets, self.excluded, self.mask_bars = state
        self.objects = list(objects)
        self.label_counts = dict(labels)
        self.mask_sets = dict(sets)
        self.revision += 1

    def _checkpoint(self) -> None:
        self._undo.append(self._state())
        if len(self._undo) > self.MAX_HISTORY:
            self._undo.pop(0)
            self._dropped += 1
        self._redo.clear()
        self.revision += 1
        self.actions += 1

    @property
    def undo_depth(self) -> int:
        """Position in the history: +1 per change or redo, -1 per undo (never reused by trimming)."""
        return self._dropped + len(self._undo)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def forget_history(self) -> None:
        """Start the history here: what is loaded now is what Ctrl+Z goes back to (a scene's masks, found
        as it opens). The depth keeps counting, so a save made earlier never looks current again."""
        self._dropped += len(self._undo)
        self._undo.clear()
        self._redo.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._state())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._state())
        self._restore(self._redo.pop())
        return True

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, obj_id: int) -> Optional[MaskObject]:
        for o in self.objects:
            if o.id == obj_id:
                return o
        return None

    def _index(self, obj_id: int) -> int:
        for i, o in enumerate(self.objects):
            if o.id == obj_id:
                return i
        raise KeyError(obj_id)

    def _replace(self, obj: MaskObject) -> None:
        self.objects[self._index(obj.id)] = obj

    def ordered(self, ids: Optional[Iterable[int]]) -> List[int]:
        """The members' ids top to bottom: *ids* in their order (a group's), None: the Final Mask's."""
        if ids is None:
            use = self.members(None)
            return [o.id for o in self.objects if use(o)]
        return list(dict.fromkeys(i for i in ids if self.get(i) is not None))

    def final_mask(self, key: str, ids: Optional[Iterable[int]] = None,
                   subtract: Iterable[int] = ()) -> Optional[np.ndarray]:
        """Union of the included Objects' masks on image *key* (*ids*: those Objects instead, a mask set).

        *subtract* (G2): those of them are taken out of what the ones above them made, top to bottom."""
        ids = None if ids is None else list(ids)
        sub = set(subtract)
        if sub & set(self.ordered(ids)):
            return blend(self.ordered(ids), sub, lambda run: self.final_mask(key, run))
        use = self.members(ids)
        m = union(o.mask(key) for o in self.objects if use(o))
        return freeze(m) if m is not None else None

    def members(self, ids: Optional[Iterable[int]]):
        if ids is None:  # the Final Mask: the base group's checked Objects (not those taken out of it, p256)
            out = next((set(b.out) for b in self.bars_or_default() if b.ids is None), set())
            return lambda o: o.included and o.id not in out
        wanted = set(ids)
        return lambda o: o.id in wanted

    def keys_with_masks(self, included_only: bool = True, ids: Optional[Iterable[int]] = None) -> List[str]:
        """Image keys (in sequence order) where at least one Object has a mask (*ids*: of those Objects)."""
        present = set()
        use = self.members(ids) if included_only or ids is not None else (lambda o: True)
        for o in self.objects:
            if not use(o):
                continue
            present.update(k for k, fs in o.frames.items() if fs.mask is not None)
        return [k for k in self.image_keys if k in present]

    # ------------------------------------------------------------------
    # Object lifecycle
    # ------------------------------------------------------------------

    def _new_name(self, label: str) -> str:
        n = self.label_counts.get(label, 0) + 1
        self.label_counts[label] = n
        return f"{label} #{n}"

    def _alloc(self, name: str, source: Source, frames: Dict[str, FrameState]) -> MaskObject:
        oid = self.next_id
        self.next_id += 1
        return MaskObject(id=oid, name=name, source=source, color=PALETTE[(oid - 1) % len(PALETTE)], frames=frames)

    def add_object(self, key: str, frame: FrameState, source: Source, label: str = "Object") -> int:
        """Create an Object with one frame on image *key*; returns its id."""
        self._checkpoint()
        obj = self._alloc(self._new_name(label), source, {key: frame})
        self.objects.append(obj)
        return obj.id

    def add_empty_object(self, source: Source = Source.SAM2_POINT, label: str = "Object") -> int:
        """Create an Object with no mask yet (New Object, p207: it is in the list before its first click)."""
        self._checkpoint()
        obj = self._alloc(self._new_name(label), source, {})
        self.objects.append(obj)
        return obj.id

    def add_detections(self, key: str, detections: Sequence[Detection]) -> List[int]:
        """Turn SAM3 detections into Objects (one undo step for all)."""
        if not detections:
            return []
        self._checkpoint()
        ids = []
        for d in detections:
            fs = FrameState.from_mask(d.mask, d.score, status=FrameStatus.DETECTED)
            obj = self._alloc(self._new_name(d.label), Source.SAM3_DETECTION, {key: fs})
            self.objects.append(obj)
            ids.append(obj.id)
        return ids

    def add_label_objects(self, frames_by_label: Dict[str, Dict[str, FrameState]], source: Source,
                          folders: Optional[Dict[str, Tuple[str, bool]]] = None) -> List[int]:
        """Create one Object per label with frames on many images (one undo step for all); *folders*: label ->
        (the mask folder it came from, black = object there)."""
        filled = {label: frames for label, frames in frames_by_label.items() if frames}
        if not filled:
            return []
        self._checkpoint()
        ids = []
        for label, frames in filled.items():
            ordered = {k: frames[k] for k in self.image_keys if k in frames}
            obj = self._alloc(self._new_name(label), source, ordered)
            if folders and label in folders:
                obj = dataclasses.replace(obj, folder=folders[label][0], folder_black=folders[label][1])
            self.objects.append(obj)
            ids.append(obj.id)
        self.adopt_folders(ids)
        return ids

    def adopt_folders(self, ids: Optional[Iterable[int]] = None) -> None:
        """Put the Objects loaded from a mask folder (*ids*, None: all) into that folder's group, out of the base
        group (p256; a project before it is moved this way when opened). No undo step of its own."""
        bars = list(self.bars_or_default())
        base = next((i for i, b in enumerate(bars) if b.ids is None), None)
        wanted = None if ids is None else set(ids)
        for o in self.objects:
            if not o.folder or (wanted is not None and o.id not in wanted):
                continue
            gi = next((i for i, b in enumerate(bars) if b.path == o.folder), None)
            if gi is None:
                bars.append(MaskBar(self._free_name(Path(o.folder).name, bars), (), path=o.folder))
                gi = len(bars) - 1
            if o.id not in bars[gi].ids:
                bars[gi] = dataclasses.replace(bars[gi], ids=bars[gi].ids + (o.id,))
            if base is not None and o.id not in bars[base].out:
                bars[base] = dataclasses.replace(bars[base], out=bars[base].out + (o.id,))
        if tuple(bars) != self.bars_or_default():
            self.mask_bars = tuple(bars)
        self.fold_base_folder()

    def fold_base_folder(self) -> None:
        """p260: a loaded folder named as the base group (the scene's masks/) is that group: no 📁 group of its
        own, its Objects back in masks. No undo step of its own."""
        bars = list(self.bars_or_default())
        base = next((b for b in bars if b.ids is None), None)
        same = [b for b in bars if base is not None and b.path and Path(b.path).name == (base.name or "masks")]
        if not same:
            return
        back = {i for b in same for i in b.ids}
        self.mask_bars = tuple(dataclasses.replace(b, out=tuple(i for i in b.out if i not in back)) if b.ids is None
                               else b for b in bars if b not in same)

    @staticmethod
    def _free_name(name: str, bars) -> str:
        used = {b.name for b in bars}
        free, n = name, 2
        while free in used:
            free, n = f"{name}{n}", n + 1
        return free

    def remove_objects(self, obj_ids: Iterable[int]) -> List[int]:
        """Remove the Objects (locked ones stay); returns the ids removed."""
        obj_ids = list(obj_ids)
        ids = {o.id for o in self.objects if o.id in set(obj_ids) and not o.locked}
        if not ids:
            return []
        self._checkpoint()
        self.objects = [o for o in self.objects if o.id not in ids]
        return [i for i in obj_ids if i in ids]

    def set_locked(self, obj_ids: Iterable[int], locked: bool) -> List[int]:
        """Lock / unlock Objects (one undo step); returns the ids that changed."""
        change = [o for o in self.objects if o.id in set(obj_ids) and o.locked != locked]
        if not change:
            return []
        self._checkpoint()
        for o in change:
            self._replace(dataclasses.replace(o, locked=locked))
        return [o.id for o in change]

    def set_mask_set(self, name: str, ids: Optional[Iterable[int]]) -> bool:
        """Save (*ids*) or delete (None) the mask set *name* — one undo step."""
        name = name.strip()
        new = tuple(sorted(set(ids))) if ids is not None else None
        if not name or self.mask_sets.get(name) == new:
            return False
        self._checkpoint()
        if new is None:
            self.mask_sets.pop(name, None)
        else:
            self.mask_sets[name] = new
        return True

    def bars_or_default(self) -> Tuple[MaskBar, ...]:
        """The Export window's masks; not set up yet: the Final Mask, then the old named sets (off)."""
        if self.mask_bars:
            return self.mask_bars
        return (MaskBar(),) + tuple(MaskBar(name, ids, on=False) for name, ids in sorted(self.mask_sets.items()))

    def set_mask_bars(self, bars: Iterable[MaskBar]) -> bool:
        """The Export window's masks, as one undo step (False: nothing changed)."""
        new = tuple(bars)
        if new == self.bars_or_default():
            return False
        self._checkpoint()
        self.mask_bars = new
        return True

    # --- folder groups (p255): the bars, as the Objects panel shows them ----------------------------------

    def group_name(self, gi: int) -> str:
        b = self.bars_or_default()[gi]
        return ("📁 " if b.path else "") + (b.name or "masks")

    def group_rows(self) -> List[Tuple[str, bool, List[Tuple[int, bool]]]]:
        """Each group: (name, written, [(Object id, on there)]) in list order."""
        out = []
        for gi, b in enumerate(self.bars_or_default()):
            if b.ids is None:
                rows = [(o.id, o.included) for o in self.objects if o.id not in b.out]
            else:
                rows = [(i, i not in b.off) for i in b.ids if self.get(i) is not None]
            out.append((self.group_name(gi), b.on, rows))
        return out

    def ungrouped(self) -> List[int]:
        """Objects in no group (exported nowhere)."""
        inside = {i for _n, _w, rows in self.group_rows() for i, _on in rows}
        return [o.id for o in self.objects if o.id not in inside]

    def _edit_groups(self, edit) -> bool:
        """*edit*(bars list, {id: included}) changes them in place; one undo step (False: nothing changed)."""
        bars, inc = list(self.bars_or_default()), {}
        edit(bars, inc)
        inc = {i: on for i, on in inc.items() if self.get(i) is not None and self.get(i).included != on}
        if tuple(bars) == self.bars_or_default() and not inc:
            return False
        self._checkpoint()
        self.mask_bars = tuple(bars)
        for i, on in inc.items():
            self._replace(dataclasses.replace(self.get(i), included=on))
        return True

    @staticmethod
    def _member(bars: list, inc: dict, gi: int, ids: Iterable[int], member: bool) -> None:
        b, ids = bars[gi], list(ids)
        if b.ids is None:
            out = [i for i in b.out if i not in ids] + ([] if member else [i for i in ids if i not in b.out])
            bars[gi] = dataclasses.replace(b, out=tuple(out))
            if member:  # taken out: its check stays (drawn, propagated), only the Final Mask leaves it (p256)
                inc.update({i: True for i in ids})
        else:
            new = [i for i in b.ids if i not in ids] if not member else list(b.ids) + [i for i in ids if i not in b.ids]
            bars[gi] = dataclasses.replace(b, ids=tuple(new), off=tuple(i for i in b.off if i not in ids))

    def set_group_member(self, gi: int, ids: Iterable[int], member: bool) -> bool:
        """Put Objects into group *gi* (on) or take them out of it."""
        return self._edit_groups(lambda bars, inc: self._member(bars, inc, gi, ids, member))

    def move_to_group(self, ids: Iterable[int], src: Optional[int], dst: int, copy: bool = False) -> bool:
        """Drag: into *dst*, out of *src* unless *copy* (an instance: in both). *src* None: from no group."""
        ids = list(ids)

        def edit(bars, inc):
            if not copy and src is not None and src != dst:
                self._member(bars, inc, src, ids, False)
            self._member(bars, inc, dst, ids, True)
        return self._edit_groups(edit)

    def set_group_on(self, gi: int, ids: Iterable[int], on: bool) -> bool:
        """Switch Objects on / off in group *gi* (they stay in it; the base group: included)."""
        ids = list(ids)

        def edit(bars, inc):
            b = bars[gi]
            if b.ids is None:
                inc.update({i: on for i in ids})
            else:
                off = [i for i in b.off if i not in ids] + ([] if on else [i for i in ids if i in b.ids])
                bars[gi] = dataclasses.replace(b, off=tuple(off))
        return self._edit_groups(edit)

    def set_group_subtract(self, gi: int, ids: Iterable[int], subtract: bool) -> bool:
        """G2: blend Objects Subtract (True) or Add in group *gi*."""
        ids = list(ids)

        def edit(bars, inc):
            b = bars[gi]
            sub = [i for i in b.sub if i not in ids] + (ids if subtract else [])
            bars[gi] = dataclasses.replace(b, sub=tuple(sub))
        return self._edit_groups(edit)

    def add_group(self, name: str = "set") -> int:
        """A new empty group (its folder <folder>_<name>); returns its index."""
        free = self._free_name(name, self.bars_or_default())
        self._edit_groups(lambda bars, inc: bars.append(MaskBar(free, ())))
        return len(self.bars_or_default()) - 1

    def remove_group(self, gi: int) -> bool:
        """Delete group *gi* (its Objects stay); the base group (the checked Objects) cannot go."""
        if self.bars_or_default()[gi].ids is None:
            return False
        return self._edit_groups(lambda bars, inc: bars.pop(gi))

    def rename_group(self, gi: int, name: str) -> bool:
        name = name.strip()  # the base group is the folder itself (a name would make it <folder>_<name>), 📁 too
        b = self.bars_or_default()[gi]
        if not name or name == self.group_name(gi) or b.ids is None or b.path:
            return False
        return self._edit_groups(lambda bars, inc: bars.__setitem__(gi, dataclasses.replace(bars[gi], name=name)))

    def set_group_written(self, gi: int, on: bool) -> bool:
        """Group *gi* written by the next Export or not."""
        return self._edit_groups(lambda bars, inc: bars.__setitem__(gi, dataclasses.replace(bars[gi], on=on)))

    def set_excluded(self, keys: Iterable[str], excluded: bool) -> List[str]:
        """Leave images out of (or take them back into) a new dataset — one undo step; returns the keys changed."""
        keys = [k for k in keys if (k in self.excluded) != excluded]
        if not keys:
            return []
        self._checkpoint()
        self.excluded = self.excluded - set(keys) if not excluded else self.excluded | set(keys)
        return keys

    def rename(self, obj_id: int, name: str) -> None:
        obj = self.get(obj_id)
        name = name.strip()
        if obj is None or not name or name == obj.name:
            return
        self._checkpoint()
        self._replace(dataclasses.replace(obj, name=name))

    def set_color(self, obj_id: int, color) -> bool:
        """p267: the Object's overlay color (r, g, b)."""
        obj = self.get(obj_id)
        if obj is None or tuple(color) == tuple(obj.color):
            return False
        self._checkpoint()
        self._replace(dataclasses.replace(obj, color=tuple(int(v) for v in color)))
        return True

    def set_included(self, obj_id: int, included: bool) -> None:
        obj = self.get(obj_id)
        if obj is None or obj.included == included:
            return
        self._checkpoint()
        self._replace(dataclasses.replace(obj, included=included))

    def duplicate(self, obj_ids: Iterable[int], key: Optional[str] = None,
                  groups: Optional[Dict[int, int]] = None) -> List[int]:
        """Copy Objects (frames, prompts, variants); the copies are independent.

        With *key* only that image's frame is copied, and Objects without a
        mask there are skipped; without it every linked frame is copied.
        p264: each copy goes into one group, under its original: *groups* id -> group (the row picked; -1: in
        none), else the first group the original is in.
        """
        src = [o for o in self.objects if o.id in set(obj_ids)]
        if key is not None:
            src = [o for o in src if o.mask(key) is not None]
        if not src:
            return []
        self._checkpoint()
        new_ids = []
        for o in src:
            frames = {key: o.frames[key]} if key is not None else dict(o.frames)
            copy = self._alloc(f"{o.name} (copy)", Source.DUPLICATE, frames)
            copy = dataclasses.replace(copy, included=o.included)
            self.objects.insert(self._index(o.id) + 1, copy)
            new_ids.append(copy.id)
            gi = (groups or {}).get(o.id)
            if gi is None:
                gi = next((g for g, (_n, _w, rows) in enumerate(self.group_rows()) if any(i == o.id for i, _on in rows)), -1)
            self._place(copy.id, o.id, gi)
        return new_ids

    def _place(self, new: int, beside: int, gi: int) -> None:
        """Put the new Object *new* in group *gi* only (-1: in none), after *beside* there. No undo step of its own."""
        bars = list(self.bars_or_default())
        for g, b in enumerate(bars):
            if b.ids is None:  # in the base group unless taken out
                if g != gi:
                    bars[g] = dataclasses.replace(b, out=b.out + (new,))
            elif g == gi:
                at = b.ids.index(beside) + 1 if beside in b.ids else len(b.ids)
                bars[g] = dataclasses.replace(b, ids=b.ids[:at] + (new,) + b.ids[at:])
        if tuple(bars) != self.bars_or_default():
            self.mask_bars = tuple(bars)

    def make_unique(self, oid: int, gi: int) -> Optional[int]:
        """p264: an Object in several groups gets its own copy (every frame) in group *gi*, in its place there;
        the other groups keep the Object. One undo step; None when it is in one group only."""
        o = self.get(oid)
        homes = [g for g, (_n, _w, rows) in enumerate(self.group_rows()) if any(i == oid for i, _on in rows)]
        if o is None or gi not in homes or len(homes) < 2:
            return None
        self._checkpoint()
        copy = dataclasses.replace(self._alloc(f"{o.name} (copy)", Source.DUPLICATE, dict(o.frames)), included=o.included)
        self.objects.insert(self._index(oid) + 1, copy)
        swap = lambda ids: tuple(copy.id if i == oid else i for i in ids)  # noqa: E731
        bars = list(self.bars_or_default())
        for g, b in enumerate(bars):
            if g == gi and b.ids is None:  # the original leaves the base group, the copy (new: in it) takes its place
                bars[g] = dataclasses.replace(b, out=b.out + (oid,), sub=swap(b.sub))
            elif g == gi:
                bars[g] = dataclasses.replace(b, ids=swap(b.ids), off=swap(b.off), sub=swap(b.sub))
            elif b.ids is None:  # the copy is in no other group
                bars[g] = dataclasses.replace(b, out=b.out + (copy.id,))
        self.mask_bars = tuple(bars)
        return copy.id

    @staticmethod
    def _added(frames: Sequence[FrameState]) -> Optional[FrameState]:
        """One frame holding the union of *frames*' masks (★ if any of them was edited by hand, else ◆ if one was
        found by SAM3, ↓ if all were imported)."""
        m = union(fs.mask for fs in frames)
        if m is None:
            return None
        statuses = {fs.status for fs in frames if fs.mask is not None}
        if FrameStatus.MANUAL in statuses:
            status = FrameStatus.MANUAL
        elif FrameStatus.DETECTED in statuses:
            status = FrameStatus.DETECTED
        elif statuses == {FrameStatus.IMPORTED}:
            status = FrameStatus.IMPORTED
        else:
            status = FrameStatus.PROPAGATED
        return FrameState.from_mask(m, status=status)

    def copy_into(self, src_id: int, dst_id: int, replace: bool, keys: Optional[Iterable[str]] = None,
                  move: bool = False) -> List[str]:
        """Copy (*move*: move) Object *src*'s masks into Object *dst*; returns the image keys changed.

        Only images where *src* has a mask are touched (*keys* narrows them,
        e.g. to the current image). ``replace``: *dst*'s frame becomes a copy
        of *src*'s (prompts included); else the two masks are added (union).
        *dst*'s other images keep their masks. *move* also takes those frames
        off *src*; *src* stays, empty if nothing is left (docs/specs/05).
        """
        src, dst = self.get(src_id), self.get(dst_id)
        if src is None or dst is None or src is dst:
            return []
        wanted = set(keys) if keys is not None else None
        changed = [
            k for k in self.image_keys
            if src.mask(k) is not None and (wanted is None or k in wanted)
        ]
        if not changed:
            return []
        self._checkpoint()
        frames = dict(dst.frames)
        for k in changed:
            old = frames.get(k)
            if replace or old is None or old.mask is None:
                frames[k] = src.frames[k]
            else:
                frames[k] = self._added([old, src.frames[k]])
        self._replace(dataclasses.replace(dst, frames=frames))
        if move:
            self._replace(dataclasses.replace(src, frames={k: f for k, f in src.frames.items() if k not in changed}))
        return changed

    MERGE_ADD = "add"  # every image: the union of the masks there
    MERGE_OVERRIDE = "override"  # every image: the mask of the first id in the order that has one

    def merge_blocked(self, obj_ids: Sequence[int]) -> List[MaskObject]:
        """The locked Objects a merge would remove."""
        return [o for o in (self.get(i) for i in dict.fromkeys(obj_ids)) if o is not None and o.locked]

    def merge(self, obj_ids: Sequence[int], name: Optional[str] = None, how: str = MERGE_ADD) -> Optional[int]:
        """Fuse two or more Objects frame by frame into the first id's Object (p263: it stays, with its id,
        color and groups; it was a new Object).

        ``add``: on every image where any of them has a mask, the merged Object
        gets the union of the masks there. ``override``: it gets the frame of
        the first Object in *obj_ids* that has one there (kept as it is, with
        its prompts), so the earlier Objects win where they overlap. The
        others are removed. The first id in *obj_ids* is the one kept (the
        last one the user picked, or the winner of an override).
        Nothing happens when one of them is locked. (Keeping the others as
        empty Objects is Move, not Merge: docs/specs/05.)
        """
        chosen = [o for o in self.objects if o.id in set(obj_ids)]
        if len(chosen) < 2 or self.merge_blocked(obj_ids):
            return None
        order = [o for o in (self.get(i) for i in dict.fromkeys(obj_ids)) if o is not None]
        self._checkpoint()
        keys = [k for k in self.image_keys if any(k in o.frames for o in chosen)]
        frames: Dict[str, FrameState] = {}
        for k in keys:
            if how == self.MERGE_OVERRIDE:
                fs = next((o.frames[k] for o in order if o.mask(k) is not None), None)
            else:
                fs = self._added([o.frames[k] for o in chosen if o.mask(k) is not None])
            if fs is not None:
                frames[k] = fs
        first = order[0]
        merged = dataclasses.replace(first, name=name or first.name, source=Source.MERGED, frames=frames,
                                     included=any(o.included for o in chosen))
        at = min(self._index(o.id) for o in chosen)
        self.objects = [o for o in self.objects if o not in chosen]
        self.objects.insert(at, merged)
        return merged.id

    # ------------------------------------------------------------------
    # Frame edits
    # ------------------------------------------------------------------

    def set_frame(self, obj_id: int, key: str, frame: Optional[FrameState]) -> None:
        """Replace (or with ``None`` remove) an Object's frame on image *key*."""
        obj = self.get(obj_id)
        if obj is None:
            return
        self._checkpoint()
        frames = dict(obj.frames)
        if frame is None:
            frames.pop(key, None)
        else:
            frames[key] = _unnoted(frame)
        self._replace(dataclasses.replace(obj, frames=frames))

    def clear_frames(self, obj_ids: Iterable[int], keys: Iterable[str]) -> int:
        """Empty the Objects' masks on images *keys*, as one undo step; returns how many masks went."""
        wanted, ids = set(keys), set(obj_ids)
        hits = [o for o in self.objects if o.id in ids and wanted & set(o.frames)]
        if not hits:
            return 0
        self._checkpoint()
        gone = 0
        for o in hits:
            gone += len(wanted & set(o.frames))
            self._replace(dataclasses.replace(o, frames={k: f for k, f in o.frames.items() if k not in wanted}))
        return gone

    def remove_frames(self, keys_by_obj: Dict[int, Iterable[str]]) -> int:
        """Remove each Object's frames on its own image keys, as one undo step; returns how many went."""
        hits = {}
        for oid, keys in keys_by_obj.items():
            o = self.get(oid)
            gone = set(keys) & set(o.frames) if o is not None else set()
            if gone:
                hits[oid] = gone
        if not hits:
            return 0
        self._checkpoint()
        for oid, gone in hits.items():
            o = self.get(oid)
            self._replace(dataclasses.replace(o, frames={k: f for k, f in o.frames.items() if k not in gone}))
        return sum(len(g) for g in hits.values())

    def add_special(self, special: Special, label: str) -> int:
        """A special Object (no masks yet); returns its id."""
        self._checkpoint()
        obj = dataclasses.replace(self._alloc(self._new_name(label), Source.SPECIAL, {}), special=special)
        self.objects.append(obj)
        return obj.id

    def set_special(self, obj_id: int, special: Optional[Special],
                    frames: Optional[Dict[str, Optional[FrameState]]] = None) -> bool:
        """A special Object's settings and the masks they make, as one undo step (*frames*: key -> frame,
        None removes it). *special* None: Apply, an ordinary Object from now on."""
        obj = self.get(obj_id)
        if obj is None:
            return False
        self._checkpoint()
        new = dict(obj.frames)
        for k, fs in (frames or {}).items():
            if fs is None:
                new.pop(k, None)
            else:
                new[k] = fs
        ordered = {k: new[k] for k in self.image_keys if k in new}
        self._replace(dataclasses.replace(obj, special=special, frames=ordered))
        return True

    def set_frames(self, updates: Dict[int, Dict[str, Optional[FrameState]]]) -> None:
        """Apply many frame updates across Objects as one undo step (propagation); None removes that frame."""
        if not updates:
            return
        self._checkpoint()
        for obj_id, per_key in updates.items():
            obj = self.get(obj_id)
            if obj is None:
                continue
            frames = dict(obj.frames)
            for k, fs in per_key.items():
                if fs is None:
                    frames.pop(k, None)
                else:
                    frames[k] = _unnoted(fs)
            self._replace(dataclasses.replace(obj, frames=frames))

    def select_variant(self, obj_id: int, key: str, index: int) -> None:
        obj = self.get(obj_id)
        fs = obj.frame(key) if obj else None
        if fs is None or not (0 <= index < len(fs.variants)) or fs.selected == index:
            return
        self.set_frame(obj_id, key, dataclasses.replace(fs, selected=index, status=FrameStatus.MANUAL))
