"""Export presets per 3DGS trainer (docs/specs/07-export-presets.md).

The Objects in a Final Mask are what training should ignore (people, cars, the
tripod). COLMAP, Brush, LichtFeld Studio and Spirula all read
``masks/<image name>.png`` (``a.jpg.png``) with black = ignored, so one layout
serves them: since v0.4-p185 they are one preset, "standard", with what to set in each trainer in its note
(they were four that wrote the same files). Postshot ignores the white parts instead, so it gets its own folder.
Rules verified against each project's source / README.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    folder: str = "masks"  # inside the scene
    pattern: str = "{name}.png"  # a.jpg -> a.jpg.png (COLMAP's own naming; Brush and LichtFeld read it too)
    object_black: bool = True  # black = ignored by the trainer; the Objects are what to ignore
    every_image: bool = True  # a mask for every image (all white where nothing is ignored)
    note: str = ""  # what to set in the trainer
    verified: str = ""
    unconfirmed_cameras: Tuple[str, ...] = ()  # camera models this trainer is not known to read
    either_name: bool = True  # reads a.png as well as a.jpg.png: into a scene, follow the masks already there
    confirmed: bool = True  # False: a rule is not confirmed yet; the Export window shows the whole note from the start
    who: str = ""  # who reads the files, in the Export window's sentences ("Postshot ignores …"); "" = the label
    plural: bool = False  # *who* is more than one ("… ignore …")
    unconfirmed_for: str = ""  # who is not known to read unconfirmed_cameras; "" = *who*

    @property
    def reader(self) -> str:
        return self.who or self.label

    def reads(self, verb: str) -> str:
        """*verb* for *reader*: "Postshot reads", "Brush, LichtFeld … read"."""
        return f"{self.reader} {verb if self.plural else verb + 's'}"


STANDARD = "standard"
PRESETS: Tuple[Preset, ...] = (
    Preset(
        STANDARD, "Brush · LichtFeld · Spirula · COLMAP",
        note="Brush, LichtFeld Studio, Spirula and COLMAP read these masks/ as they are (black is ignored, white is "
             "trained); in LichtFeld set Training > Mask Mode to Ignore (its default None leaves masks unused). "
             "Brush finds masks/ by itself. Spirula uses them as they are and will not AI-mask over them. "
             "COLMAP (--ImageReader.mask_path, no features from black pixels) reads a.jpg.png only: if the masks "
             "here follow a.png, export a copy with Custom for it.",
        verified="Brush README and brush-dataset source (masks/img.png or masks/img.jpg.png); LichtFeld source: "
                 "masks/ (also mask, segmentation), a.png or a.jpg.png, Ignore mode: black is ignored; Spirula "
                 "source: DatasetParser mask_dir = masks, sfm/core/Mask.h (a.png or a.jpg.png, 0 = ignore); "
                 "COLMAP documentation",
        unconfirmed_cameras=("SPHERICAL", "EQUIRECTANGULAR"),
        who="Brush, LichtFeld, Spirula and COLMAP",
        plural=True,
        unconfirmed_for="Brush",
    ),
    Preset(
        "postshot", "Postshot",
        folder="masks_postshot",
        pattern="{stem}.png",
        object_black=False,
        note="Postshot's Remove Occluders ignores the WHITE parts, the other way round from the rest, so these go "
             "to their own folder: drop the files on the Image Set's Image Masks and set Mask Mode = Remove Occluders.",
        verified="Postshot User Guide (Image Set > Mask Mode); how files pair with images is not documented — "
                 "named like the images (a.png), check that they pair",
        either_name=False,
        confirmed=False,
    ),
)
# the trainer presets before v0.4-p185, all the same files: a saved choice of one opens Standard
FORMER = {"brush": STANDARD, "lichtfeld": STANDARD, "spirula": STANDARD, "colmap": STANDARD}
# A camera rig without a model (docs/specs/06-colmap.md 2.1 R3): no trainer to name yet, the layout they all read
RIG = Preset(
    "rig", "Camera rig dataset",
    note="Masks go to masks/cam0, masks/cam1 … beside images/, named as COLMAP names them (a.jpg.png): "
         "black is ignored, white is trained, as Brush, LichtFeld Studio and Spirula read them.",
    verified="docs/specs/06-colmap.md 2.1 (the COLMAP layout of the presets above)",
    who="Brush, LichtFeld and Spirula",
    plural=True,
)
CUSTOM = "custom"  # the dialog's own choices (the export as before v0.4-p24)


def current(key: Optional[str]) -> Optional[str]:
    """*key* as it is now: a former trainer preset's key is Standard's."""
    return FORMER.get(key, key) if key is not None else None


def preset(key: Optional[str]) -> Optional[Preset]:
    key = current(key)
    return next((p for p in PRESETS + (RIG,) if p.key == key), None)
