"""Masking presets: which steps a scene gets (people, lens edge, sky) and with what settings.

A preset is a JSON file::

    {
      "name": "osmo360-selfie-stick",
      "title": "OSMO 360 dual fisheye on a selfie stick",
      "description": "...",
      "checked_on": ["0022 cam0 94 frames: IoU 0.943 against hand-checked masks"],
      "person": {"labels": ["person", "black pole"], "attach": ["bag"], "threshold": 0.4, "grow": 2},
      "lens": {"radius": 98.0, "cx": 0.34, "cy": -3.16, "margin": 0.0, "sfm_radius": 95.0},
      "sky": {"threshold": 50}
    }

A step left out (or null) is not run; a setting left out takes the command's default. Built-in presets
ship in ``src/batchmask/builtin/``; your own go to ``mask_presets/`` in the app folder (or the folder in
the ``SMS_MASK_PRESETS`` environment variable), and any JSON file can be named by its path.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
BUILTIN_DIR = Path(__file__).resolve().parent / "builtin"
ENV = "SMS_MASK_PRESETS"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class PersonStep:
    """SAM3 text prompts: *labels* always masked, *attach* only where touching them (src/core/people.py)."""

    labels: List[str] = field(default_factory=lambda: ["person"])
    attach: List[str] = field(default_factory=list)
    threshold: float = 0.4
    touch: int = 16
    grow: int = 2
    max_side: int = 1024
    # p142: SAM3 on every frame stays the default; keyframes N > 1 adds SAM2 propagation from every N-th frame,
    # union keeps SAM3 on every frame and adds the propagation on top (src/cli.py ``person --keyframes --union``)
    keyframes: int = 0
    union: bool = False
    # p240 (F4): a fixed mask by vote (src/cli.py ``fixed``): SAM3 for these prompts alone (e.g. "black pole"), the
    # pixels found in fixed_share % of each camera folder's frames kept, grown, multiplied in. Empty = none
    fixed: List[str] = field(default_factory=list)
    fixed_share: float = 60.0
    fixed_grow: int = 0
    # p302 (contract 11): a fixed mask from a picture per camera folder ({"cam0": "<png>"}, "." = no camera folders),
    # 8-bit gray, black = masked (as fixed_masks/), scaled to the frame (nearest), grown by fixed_grow, OR the vote.
    # No SAM: a selfie stick on the same pixels of every frame needs no finding (the batch tool's OSMO templates)
    fixed_image: Dict[str, str] = field(default_factory=dict)
    # these prompts (e.g. "black pole") masked as labels, but only the pieces reaching the bottom centre of the frame:
    # a selfie stick at any angle, not the posts and lamps the same words find (src/core/people.py from_bottom).
    # Empty = none
    stick: List[str] = field(default_factory=list)
    # p242: this % of the image height at the bottom always masked: a 360 panorama's nadir, where the hand and the
    # pole stretch along the bottom edge and SAM3 does not see them. 0 = none
    bottom: float = 0.0
    # p244 (mask layers L2): these prompts (e.g. "car") found in the same SAM3 call, their own layer car_masks/,
    # grown as the people. Empty = none
    cars: List[str] = field(default_factory=list)
    # p245: in this % at the bottom of a 2:1 panorama the people are looked for again in the frame seen straight down
    # (the photographer under the camera, from above): only what is found there masked, the ground beside it kept.
    # 0 = none. p291: past what the down view sees (nadir_fov / 3.6 %, 41.7 at 150) = the whole view
    nadir: float = 0.0
    # p288 (p290 had it in %, p291 back): degrees across the down view (an equidistant fisheye, p287), 60-180,
    # clamped by cli person; wider sees higher up the panorama
    nadir_fov: float = 150.0
    # p286: 2:1 panoramas asked with their left quarter copied after the right edge (a person crossing the seam one
    # piece). Off by default: SAM3 mostly finds both halves anyway
    # p292: how much, a share of the width (0.25 = the left quarter), 0 = off; true / false (p286-p291) read as 0.25 / 0
    seam: float = 0.0

    def __post_init__(self):
        if isinstance(self.seam, bool):
            self.seam = 0.25 if self.seam else 0.0


@dataclass
class LensStep:
    """The fisheye image circle, found per camera folder unless *radius* is set (src/cli.py ``lens``)."""

    margin: float = 7.0  # src.core.special.LENS_MARGIN
    samples: int = 16
    radius: Optional[float] = None
    cx: float = 0.0
    cy: float = 0.0
    # p130: a second, tighter circle for SfM only (radius / center in %, fixed, no margin): ``run`` also writes
    # ``masks_sfm/`` with it. The wide circle above keeps the lenses' overlap for stitching and training;
    # this one leaves out the distorted rim the SfM splits on (src.core.special LENS_SFM). None = no SfM masks
    sfm_radius: Optional[float] = None
    sfm_cx: float = 0.0
    sfm_cy: float = 0.0


@dataclass
class SkyStep:
    """The Sky special Object's settings, with the edge decided at full resolution (src/cli.py ``sky``)."""

    threshold: float = 50.0
    grow: int = 0
    top_only: bool = False
    refine: bool = True
    edges: bool = True
    max_side: int = 1024
    # p304: the side the sky model sees the image at (320 before: small sky pieces behind buildings missed)
    model_input: int = 640
    # By Color on the full-size mask (p109): the settings as the app saves a By Color preset, None = none
    color: Optional[dict] = None
    # p110's tree tips rule, gone since p194 (By Color's second pass, src/core/sky_sam2.py ``BY_COLOR_AGAIN``, does
    # its work): still read so older presets load, not used
    tree_tips: bool = False
    # with By Color, its brightness range and colors picked from the dataset's frames instead of the preset's
    # (p167, src/core/sky_auto.py): a preset is picked in one scene, the rules fit any (user's decision, 10-12)
    auto_rules: bool = True
    # with auto_rules off: the preset's colors, the dataset's saturated sky blues added first (src/core/sky_blue.py)
    auto_blue: bool = True
    # an optional last step (p167): what SAM3 finds for these prompts is taken out of the sky (buildings, walls,
    # water: where bright and blue-gray colors spill); empty = none. SAM3 on every frame, about 3 GB and 2.8 s a frame
    remove_labels: List[str] = field(default_factory=list)
    remove_threshold: float = 0.4
    # an optional step (p177): what SAM3 finds for "sky", shrunk by this many px at full size, added to the sky as
    # SAM2 adds (sure sky only, its coarse edge left out); 0 = none. 32 on 0022: missed 0.91 -> 0.80 %, spill 1.00 -> 1.01 %
    # Since p181 the floater fill gets the same on 0022 on the CPU: kept as an option to turn on with remove_labels
    sam3_sky: int = 0
    sam3_sky_threshold: float = 0.3
    # with By Color (p181): small bluish not-sky islands far out in open sky filled (src/core/refine.py
    # ``sky_floaters``: cloud shadows, deep blue streaks; wires, twig clusters and gray-green leaves stay)
    floaters: bool = True
    # an optional step (p192): sky pieces over this many px from the main sky and outside what SAM3 finds for trees
    # taken out (src/core/refine.py ``far_outside_trees``: white flowers on the ground; also some real sky in wide
    # gaps between trees); 0 = none. SAM3 on every frame, about 3 GB
    outside_trees: int = 0
    # thin dark power lines in the sky taken out (p249, src/core/refine.py ``sky_wires``), grown this many px (at a
    # 3840 px long side); 0 = none
    wires: int = 0


STEPS = {"person": PersonStep, "lens": LensStep, "sky": SkyStep}


@dataclass
class MaskPreset:
    name: str
    title: str = ""
    description: str = ""
    checked_on: List[str] = field(default_factory=list)  # data the settings were checked on, with the result
    person: Optional[PersonStep] = None
    lens: Optional[LensStep] = None
    sky: Optional[SkyStep] = None
    path: Optional[Path] = field(default=None, compare=False)  # where it was read from
    builtin: bool = field(default=False, compare=False)

    @property
    def steps(self) -> List[str]:
        return [s for s in STEPS if getattr(self, s) is not None]

    def to_dict(self) -> dict:
        d = {"name": self.name, "title": self.title, "description": self.description,
             "checked_on": list(self.checked_on)}
        for s in STEPS:
            step = getattr(self, s)
            d[s] = None if step is None else asdict(step)
        return d

    @staticmethod
    def from_dict(d: dict, path: Optional[Path] = None, builtin: bool = False) -> "MaskPreset":
        where = f" in {path}" if path else ""
        if not isinstance(d, dict):
            raise ValueError(f"a preset is a JSON object{where}")
        known = {"name", "title", "description", "checked_on", *STEPS}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown preset key(s){where}: {', '.join(unknown)} (known: {', '.join(sorted(known))})")
        name = d.get("name") or (path.stem if path else "")
        check_name(name)
        steps = {}
        for s, cls in STEPS.items():
            v = d.get(s)
            if v is None or v is False:
                steps[s] = None
                continue
            if v is True:
                v = {}
            if not isinstance(v, dict):
                raise ValueError(f"'{s}'{where} is an object of settings, true or null")
            allowed = {f.name for f in fields(cls)}
            bad = sorted(set(v) - allowed)
            if bad:
                raise ValueError(f"unknown '{s}' setting(s){where}: {', '.join(bad)} (known: {', '.join(sorted(allowed))})")
            v = dict(v)
            for key in ("labels", "attach", "remove_labels", "fixed", "cars", "stick"):
                if key in v and isinstance(v[key], str):
                    v[key] = split(v[key])
            pics = v.get("fixed_image")
            if pics is not None and not (isinstance(pics, dict) and all(
                    isinstance(k, str) and isinstance(x, str) and x for k, x in pics.items())):
                raise ValueError(f"'{s}.fixed_image'{where}: an object of camera folder -> picture path "
                                 f'(e.g. {{"cam0": "fixed/cam0.png"}})')
            steps[s] = cls(**v)
        checked = d.get("checked_on") or []
        return MaskPreset(name=name, title=d.get("title", ""), description=d.get("description", ""),
                          checked_on=[checked] if isinstance(checked, str) else list(checked),
                          path=path, builtin=builtin, **steps)

    def summary(self) -> str:
        """One line per step, for logs and lists."""
        lines = []
        if self.person:
            p = self.person
            lines.append(f"person: {'; '.join(p.labels)}"
                         + (f" + stick from the bottom centre: {'; '.join(p.stick)}" if p.stick else "")
                         + (f" + touching {'; '.join(p.attach)}" if p.attach else "")
                         + f" (score >= {p.threshold}, grow {p.grow} px)"
                         + (f"; SAM3 every frame + propagation from every {p.keyframes}th (union)" if p.union and p.keyframes > 1
                            else f"; SAM3 every {p.keyframes}th frame, propagation between" if p.keyframes > 1 else "")
                         + (f"; fixed mask: {'; '.join(p.fixed)} in {p.fixed_share:g} % of a camera's frames"
                            f" (grow {p.fixed_grow} px)" if p.fixed else "")
                         + (f"; fixed mask from a picture: {', '.join(sorted(p.fixed_image))}" if p.fixed_image else "")
                         + (f"; bottom {p.bottom:g} % of the height masked" if p.bottom > 0 else "")
                         + (f"; nadir {p.nadir:g} %: people looked for again seen straight down"
                            + (f" ({p.nadir_fov:g} degrees)" if p.nadir_fov != 150 else "") if p.nadir > 0 else "")
                         + ("; the panorama's seam wrapped" + (f" ({p.seam:g} of the width)" if p.seam != 0.25 else "")
                            if p.seam else "")
                         + (f"; cars apart: {'; '.join(p.cars)}" if p.cars else ""))
        if self.lens:
            c = self.lens
            lines.append("lens: " + (f"radius {c.radius} %" if c.radius is not None else "circle found per camera folder")
                         + f", margin {c.margin} %"
                         + (f"; SfM circle radius {c.sfm_radius} % (masks_sfm/)" if c.sfm_radius is not None else ""))
        if self.sky:
            k = self.sky
            lines.append(f"sky: threshold {k.threshold}" + ("" if k.edges else ", no full-resolution edges")
                         + ((", By Color picked from the data (auto rules)" if k.auto_rules else ", By Color from the preset")
                            if k.color is not None else "")
                         + ("; bluish floaters filled" if k.color is not None and k.floaters else "")
                         + (f"; SAM3 sky (shrunk {k.sam3_sky} px) added" if k.sam3_sky > 0 else "")
                         + (f"; pieces over {k.outside_trees} px out, outside SAM3's trees, taken out"
                            if k.outside_trees > 0 else "")
                         + (f"; power lines taken out (grown {k.wires} px)" if k.wires > 0 else "")
                         + (f"; SAM3 takes out {'; '.join(k.remove_labels)}" if k.remove_labels else ""))
        return "\n".join(lines) or "(no steps)"


def split(text: str) -> List[str]:
    """``"person; black pole"`` -> ``["person", "black pole"]`` (also commas and new lines)."""
    from src.core.prompts import split_labels

    return split_labels(text)


def check_name(name: str) -> None:
    if not name or not _NAME.match(name):
        raise ValueError(f"preset name {name!r}: letters, digits, '.', '_' or '-' only (a file name)")


def user_dir() -> Path:
    return Path(os.environ[ENV]) if os.environ.get(ENV) else ROOT / "mask_presets"


def read_preset(path: Path, builtin: bool = False) -> MaskPreset:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from e
    return MaskPreset.from_dict(data, Path(path), builtin)


def list_presets() -> List[MaskPreset]:
    """Yours first, then the built-in ones (a file that does not read is left out, see :func:`broken_presets`)."""
    out: Dict[str, MaskPreset] = {}
    for folder, builtin in ((user_dir(), False), (BUILTIN_DIR, True)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.json")):
            try:
                pr = read_preset(p, builtin)
            except (ValueError, OSError, TypeError):
                continue
            out.setdefault(pr.name, pr)
    return list(out.values())


def broken_presets() -> List[str]:
    """Preset files that do not read, with why."""
    bad = []
    for folder in (user_dir(), BUILTIN_DIR):
        for p in sorted(folder.glob("*.json")) if folder.is_dir() else ():
            try:
                read_preset(p)
            except (ValueError, OSError, TypeError) as e:
                bad.append(f"{p}: {e}")
    return bad


def find_preset(name_or_path: str) -> MaskPreset:
    """A preset by name (yours, then built-in) or by the path of its JSON file."""
    p = Path(name_or_path)
    if p.suffix.lower() == ".json" or p.is_file():
        if not p.is_file():
            raise ValueError(f"no preset file {p}")
        return read_preset(p)
    for pr in list_presets():
        if pr.name == name_or_path:
            return pr
    names = ", ".join(pr.name for pr in list_presets()) or "none"
    raise ValueError(f"no preset named {name_or_path!r} (presets: {names}; or give a .json file's path)")


def save_preset(preset: MaskPreset, folder: Optional[Path] = None, overwrite: bool = False) -> Path:
    """Write *preset* as ``<name>.json`` in *folder* (your preset folder). A built-in name is refused: a copy
    of a built-in one is saved under a new name, so the shipped one always means what it says."""
    check_name(preset.name)
    if folder is None and any(pr.builtin and pr.name == preset.name for pr in list_presets()):
        raise ValueError(f"{preset.name!r} is a built-in preset: save your version under another name")
    folder = folder or user_dir()
    path = folder / f"{preset.name}.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists (overwrite to replace it)")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(preset.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def with_changes(preset: MaskPreset, name: Optional[str] = None, steps: Sequence[str] = (), **changes) -> MaskPreset:
    """A copy of *preset*: *changes* like ``person={"labels": [...]}`` merged into a step (made if missing),
    ``lens=None`` dropping one; *name* renames it (and forgets where it came from)."""
    d = preset.to_dict()
    for s in steps:
        d[s] = d.get(s) or {}
    for s, v in changes.items():
        if s not in STEPS:
            d[s] = v
        elif v is None:
            d[s] = None
        else:
            d[s] = dict(d.get(s) or {}, **v)
    if name:
        d["name"] = name
    return MaskPreset.from_dict(d, None if name else preset.path, False if name else preset.builtin)
