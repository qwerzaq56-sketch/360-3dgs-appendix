"""The sky recipe: how a sky mask is made, in one place (p197, R1 of the sky recipe plan, skyrecipe.html).

A recipe is a name (which order of steps, kept so older ones can be made again) and its settings
(:class:`SkyRecipe`: the values that change the result). :class:`SkyMaker` makes the masks:

- ``prepare(images, keys, settings)``: what is decided once for a dataset (the automatic By Color rules, or the
  sky blues added) and the engines the recipe needs;
- ``make(rgb)``: one image's sky at full size and what to note about it. The order of the steps is only here.

:func:`needs` says which models and how much GPU a recipe wants, :func:`fingerprint` tells two runs apart (the
settings, the step order's name and version, the model files and the px rule of p196).

``cli sky`` (and ``run``'s sky step) only turn their options into a recipe and call these (R1); the app's Sky
Object calls the same in R2.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.parts import CHECKPOINTS

ROOT = Path(__file__).resolve().parents[2]
SKY_MODEL = CHECKPOINTS / "sky" / "skyseg.onnx"
SAM3_MODEL = CHECKPOINTS / "sam3" / "sam3.pt"
SAM3_GPU_NEEDED = 5.0  # GB free before a recipe with a SAM3 step starts (as person: SAM3 peaked at 4.2 GB on 0022)

# The step orders by name (p number of the change that made them, user's rule 10-14). A new order gets a new
# name and becomes DEFAULT_RECIPE; the old ones stay so they can be made again.
RECIPES = {
    # model -> full-size edge -> By Color twice + SAM2 (p192, p194) -> SAM3 sky -> floaters -> outside trees ->
    # remove labels; px values scaled to the image's long side / 3840 (p196)
    "sky-p196": 1,
}
DEFAULT_RECIPE = "sky-p196"


@dataclass(frozen=True)
class SkyRecipe:
    """A recipe's settings: the batch preset's ``sky`` step (:class:`src.batchmask.presets.SkyStep`) without the
    retired ``tree_tips``."""

    name: str = DEFAULT_RECIPE
    threshold: float = 50.0
    grow: int = 0
    top_only: bool = False
    refine: bool = True
    edges: bool = True  # the edge decided again at full resolution (src/core/sky_edges.py)
    max_side: int = 1024
    model_input: int = 640  # p304: the side the sky model sees the working image at (src/core/special.py SKY_INPUT)
    color: Optional[dict] = None  # By Color settings as the app saves a preset; None = the model's mask only
    auto_rules: bool = True  # with color: brightness and colors picked from the dataset (p167)
    auto_blue: bool = True  # with color and auto_rules off: the dataset's sky blues added (p167)
    remove_labels: Tuple[str, ...] = ()
    remove_threshold: float = 0.4
    sam3_sky: int = 0  # px: SAM3's "sky" shrunk by this much, added (p177); 0 = none
    sam3_sky_threshold: float = 0.3
    floaters: bool = True  # with color: small bluish islands in open sky filled (p181)
    outside_trees: int = 0  # px: far pieces outside SAM3's trees taken out (p192); 0 = none
    wires: int = 0  # px: thin dark lines (power lines) taken out, grown by this much (p249); 0 = none

    @property
    def removing(self) -> List[str]:
        return [t for t in self.remove_labels if t]

    @property
    def sam3(self) -> bool:
        return bool(self.removing) or self.sam3_sky > 0 or self.outside_trees > 0


@dataclass(frozen=True)
class RecipeOption:
    """How a :class:`SkyRecipe` value is shown wherever it can be set (the app's Sky panel, File › Batch Masking,
    the batch tool's job settings), so they all draw it the same way from :data:`SKY_OPTIONS`.
    *group*: ``basic`` (shown), ``sam3`` (optional SAM3 steps: folded, off) or ``advanced`` (folded). *kind*:
    ``name`` (a name of :data:`RECIPES`), ``color`` (a By Color preset or none), ``bool``, ``int``, ``float``,
    ``labels`` (words). *requires*: the value that must be set (truthy) for this one to matter; *gpu_gb*: the GPU
    memory it brings in when on (0 = none of its own). *label* / *tip* in English (the app), *ko* / *tip_ko* in Korean
    (the batch tool); *min* / *max* / *step* / *unit* for the numbers; *on*: for a number whose 0 means off, the
    value to put in when it is turned on (show it as a check box and its number, p224); for ``labels``, the words
    (empty = off) to put in when turned on (a check box and its words, p227). *with_group*: turned on (with *on*)
    when its group's switch is (:data:`GROUP_SWITCHES`, p229)."""

    group: str
    kind: str
    label: str
    tip: str
    ko: str
    tip_ko: str
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    unit: str = ""
    requires: str = ""
    gpu_gb: float = 0.0
    cli: str = ""
    on: Optional[Union[float, Tuple[str, ...]]] = None  # 0 / empty = off: the measured value to put in when on
    with_group: bool = False


SAM2_GB = 1.0  # src/core/sky_sam2.py SKY_GPU_NEEDED, written out so this table needs no import
# Every SkyRecipe value, in the order to show them (a test checks none is missing)
SKY_OPTIONS = {
    "color": RecipeOption(
        "basic", "color", "Colors", "By Color twice at full resolution, then SAM2 brings back the sky pieces it left "
        "out. Off: the sky model's mask only (no GPU)", "색으로 다듬기",
        "원본 크기에서 By Color 두 번, 그다음 SAM2가 빠진 하늘을 되살림. 끄면 하늘 모델 마스크만(GPU 안 씀)",
        gpu_gb=SAM2_GB, cli="--color-preset / --no-color"),
    "auto_rules": RecipeOption(
        "basic", "bool", "Pick colors from this dataset", "By Color's brightness and sky colors picked from this "
        "dataset's frames instead of the preset's", "데이터셋에서 색 고르기",
        "By Color의 밝기 · 하늘 색을 프리셋 대신 이 데이터셋 프레임에서 고름", requires="color",
        cli="--no-auto-rules"),
    "floaters": RecipeOption(
        "basic", "bool", "Fill small spots in open sky", "Small bluish not-sky spots far out in open sky (cloud "
        "shadows, deep blue streaks) filled as sky", "작은 조각 메우기",
        "트인 하늘 한가운데 남은 작고 푸르스름한 '하늘 아님' 조각(구름 그림자, 짙은 파란 줄)을 하늘로 채움",
        requires="color", cli="--no-floaters"),
    "wires": RecipeOption(
        "basic", "int", "Remove power lines",
        "Thin dark lines across the sky (power lines) taken out, widened by this much: a sky panorama made from many "
        "frames otherwise keeps them as faint curves. Long straight-ish lines only, cloud specks stay. 0 = off",
        "전선 빼기",
        "하늘을 가로지르는 가늘고 어두운 선(전선)을 이만큼 넓혀 뺌: 안 빼면 여러 프레임으로 만든 하늘 파노라마에 "
        "희미한 곡선으로 남음. 길게 이어진 선만, 구름 얼룩은 그대로. 0 = 끔", 0, 32, 1, "px", cli="--wires", on=4),
    # p229 (user 10-15): one switch "Use SAM3" turns on the group; the names say what each does. Measured on 0022's
    # truth (6 frames) and 0015 (5 frames, buildings), workspace/review/2026-10-15_sky_sam3_steps
    "outside_trees": RecipeOption(
        "sam3", "int", "Remove stray sky far from the sky",
        "Pieces taken as sky that are this far from the main sky and not in the trees SAM3 finds are taken out: "
        "white flowers on the ground, bright things below the horizon. Some real sky in wide gaps between trees "
        "can go too. 0 = off",
        "떨어진 가짜 하늘 빼기",
        "하늘로 잡혔지만 본 하늘에서 이만큼 넘게 떨어져 있고 SAM3가 찾은 나무 안도 아닌 조각을 뺌: 땅의 흰 꽃, 지평선 "
        "아래 밝은 것. 나무 사이 넓은 틈의 진짜 하늘이 조금 빠질 수 있음. 0 = 끔", 0, 1000, 10, "px",
        requires="color", gpu_gb=SAM3_GPU_NEEDED, cli="--outside-trees", on=150, with_group=True),
    "remove_labels": RecipeOption(
        "sam3", "labels", "Remove what SAM3 finds by name",
        "What SAM3 finds for these English words is taken out of the sky: far buildings' walls and glass the sky "
        "color spills into, water that mirrors the sky. Words split by ;. On 0015 up to 27k px a frame of building "
        "taken out, on 0022's forest nothing. Empty = off",
        "이름으로 찾은 것 빼기",
        "SAM3가 이 영어 낱말로 찾은 곳을 하늘에서 뺌: 하늘색이 번진 먼 건물 벽 · 유리, 하늘이 비친 물. 낱말은 ;로 "
        "나눔. 0015에서 건물을 장당 최대 2.7만 px 뺌, 0022 숲에서는 뺀 것 없음. 비우면 끔",
        gpu_gb=SAM3_GPU_NEEDED, cli="--remove-labels",
        # p227: on 0015 these took out far buildings' walls the sky spilled into (up to 27.5k px a frame), on 0022's
        # truth nothing (no buildings); with SAM3 on for another step about 0.5 s a frame more. p305: "building" alone
        # (1021 dataset: it took out the glass and walls as "window;glass;building" did; the OSMO preset's word)
        on=("building",), with_group=True),
    "sam3_sky": RecipeOption(
        "sam3", "int", "Fill with the sky SAM3 finds",
        "What SAM3 finds as sky, shrunk by this much, added as sure sky (gaps between clouds). Off when the switch "
        "is turned on: the floater fill and SAM2 fill those already (0022: nothing added), and on 0015 it made a "
        "greenhouse roof and wires sky. 0 = off",
        "SAM3가 찾은 하늘로 메우기",
        "SAM3가 하늘로 찾은 곳을 이만큼 깎아 확실한 하늘로 더함(구름 사이 틈). SAM3를 켜도 꺼진 채: 작은 조각 메우기와 "
        "SAM2가 이미 메움(0022에서 더한 것 0), 0015에서 비닐하우스 지붕 · 전선을 하늘로 만듦. 0 = 끔", 0, 128, 8, "px",
        gpu_gb=SAM3_GPU_NEEDED, cli="--sam3-sky", on=32),
    "name": RecipeOption(
        "advanced", "name", "Recipe", "Which way of making the sky (the newest is the default; older ones stay to "
        "compare or go back)", "레시피", "하늘을 만드는 방법(최신이 기본, 예전 것은 비교 · 되돌리기용)"),
    "threshold": RecipeOption(
        "advanced", "float", "Threshold", "How sure the sky model must be that a pixel is sky (higher: less sky)",
        "하늘 문턱", "모델이 이만큼 이상 하늘이라고 본 곳을 하늘로(높이면 하늘이 줄어듦)", 1, 99, 5, "%",
        cli="--threshold"),
    "grow": RecipeOption(
        "advanced", "int", "Grow / shrink", "Widen (+) or narrow (−) the model's sky, at its working size",
        "넓힘 · 줄임", "모델 하늘을 넓히거나(+) 좁힘(−), 작업 해상도 기준", -32, 32, 1, "px", cli="--grow"),
    "top_only": RecipeOption(
        "advanced", "bool", "Top only", "Drop sky-like pieces below the horizon (windows, water, reflections)",
        "위쪽만", "지평선 아래의 하늘 같은 조각(창문, 물, 반사)을 버림", cli="--top-only"),
    "refine": RecipeOption(
        "advanced", "bool", "Refine edges", "The sky model's own edge snap to the image's colors (CPU; not SAM2)",
        "경계 다듬기", "하늘 모델 자체의 경계를 사진 색에 맞춤(CPU, SAM2 아님)", cli="--no-refine"),
    "edges": RecipeOption(
        "advanced", "bool", "Edges at full resolution", "The model's edge decided again on the full-size image",
        "가장자리 맞춤", "줄여 본 경계를 원본 크기 사진에서 다시 정함", cli="--no-edges"),
    "max_side": RecipeOption(
        "advanced", "int", "Working size", "The longer side the sky model works at", "작업 해상도",
        "하늘 모델이 줄여 보는 크기(긴 변)", 512, 2048, 256, "px", cli="--max-side"),
    "model_input": RecipeOption(
        "advanced", "int", "Model input size",
        "The square the sky model sees the image at. 640 finds small sky pieces cut off behind buildings that 320 "
        "(the model's own size) misses; about 1.3 s more a frame on the CPU", "모델 입력 크기",
        "하늘 모델이 사진을 줄여 보는 정사각형 크기. 640은 320(모델 원래 크기)이 놓치는, 건물 뒤에 떨어진 작은 하늘 "
        "조각을 찾음. CPU로 장당 약 1.3 s 더", 320, 1024, 64, "px", cli="--model-input"),
    "auto_blue": RecipeOption(
        "advanced", "bool", "Add this dataset's blues", "With dataset colors off: the preset's colors with this "
        "dataset's saturated sky blues added", "데이터셋 파랑 더하기",
        "데이터셋에서 색 고르기를 끈 때: 프리셋 색에 이 데이터셋의 진한 하늘 파랑을 더함", requires="color",
        cli="--no-auto-blue"),
    "sam3_sky_threshold": RecipeOption(
        "advanced", "float", "SAM3 sky threshold", "How sure SAM3 must be of its sky", "SAM3 하늘 문턱",
        "SAM3가 하늘이라고 볼 확신 기준", 0.05, 0.95, 0.05, requires="sam3_sky",
        cli="--sam3-sky-threshold"),
    "remove_threshold": RecipeOption(
        "advanced", "float", "SAM3 take-out threshold", "How sure SAM3 must be of what it takes out",
        "SAM3 빼기 문턱", "SAM3가 뺄 것이라고 볼 확신 기준", 0.05, 0.95, 0.05, requires="remove_labels",
        cli="--remove-threshold"),
}


@dataclass(frozen=True)
class GroupSwitch:
    """A group's one switch (p229): off, its options are 0 / empty and greyed; on, the ones *with_group* get their
    *on* value and all can be changed."""

    label: str
    tip: str
    ko: str
    tip_ko: str
    gpu_gb: float = 0.0


GROUP_SWITCHES = {
    "sam3": GroupSwitch(
        "Use SAM3", "SAM3 (the model that finds things by words) checks the sky once more: stray sky far from the "
        "sky and far buildings taken out. About 5 GB of GPU memory and 2-2.5 s more a frame (3840²)",
        "SAM3 쓰기", "SAM3(낱말로 물체를 찾는 모델)로 하늘을 한 번 더 확인: 떨어진 가짜 하늘과 먼 건물을 뺌. GPU 약 5 GB, "
        "장당 2~2.5 s 더(3840²)", gpu_gb=SAM3_GPU_NEEDED),
}


def group_on(group: str) -> dict:
    """The values *group*'s switch puts in when turned on: {field: on} for its options with *with_group*, the
    others 0 / empty."""
    return {k: (o.on if o.with_group else (() if o.kind == "labels" else 0))
            for k, o in SKY_OPTIONS.items() if o.group == group}


def option_groups() -> dict:
    """:data:`SKY_OPTIONS` by group, in order: {"basic": [field, ...], "sam3": [...], "advanced": [...]}."""
    out = {"basic": [], "sam3": [], "advanced": []}
    for k, o in SKY_OPTIONS.items():
        out[o.group].append(k)
    return out


def recipe(name: str = DEFAULT_RECIPE, **values) -> SkyRecipe:
    """The recipe *name* with *values* over its defaults (unknown names or values raise)."""
    if name not in RECIPES:
        raise KeyError(f"no sky recipe {name!r} (known: {', '.join(RECIPES)})")
    if "remove_labels" in values:
        values["remove_labels"] = tuple(values["remove_labels"] or ())
    return replace(SkyRecipe(name=name), **values)


def needs(r: SkyRecipe) -> dict:
    """What *r* needs: SAM2 (with By Color), SAM3 (any SAM3 step) and the GPU memory to start with (GB, 0 = the
    CPU is enough)."""
    from src.core.sky_sam2 import SKY_GPU_NEEDED

    sam2 = r.color is not None
    return {"sam2": sam2, "sam3": r.sam3,
            "gpu_gb": SAM3_GPU_NEEDED if r.sam3 else SKY_GPU_NEEDED if sam2 else 0.0}


def fingerprint(r: SkyRecipe, model_files: Sequence[Path] = ()) -> str:
    """Tells two runs apart: *r*'s settings, its step order's version, the finish's version, the px reference of
    p196 and each model file's name and size."""
    from src.core.refine import SKY_REF_SIDE
    from src.core.sky_sam2 import FINISH_VERSION

    files = []
    for p in model_files:
        p = Path(p)
        files.append([p.name, p.stat().st_size if p.is_file() else None])
    rec = {k: v for k, v in asdict(r).items() if not (k == "wires" and not v)}  # p249: off = the prints before
    data = {"recipe": rec, "order": RECIPES.get(r.name), "finish": FINISH_VERSION, "px_ref": SKY_REF_SIDE,
            "models": files}
    return hashlib.sha1(json.dumps(data, sort_keys=True, default=list).encode()).hexdigest()[:12]


class SkyMaker:
    """Makes the sky of a dataset's images with a recipe. *engine*(sam3_model, device): SAM3 (and SAM2) loaded;
    *sam2_engine*(device): SAM2 alone loaded."""

    def __init__(self, r: SkyRecipe, model_path: Path = SKY_MODEL, sam3_model: Path = SAM3_MODEL,
                 device: str = "cuda", engine: Optional[Callable] = None, sam2_engine: Optional[Callable] = None,
                 sam2_model: Optional[Path] = None, log: Callable[[str], None] = print, model=None):
        """*model*: the sky model already loaded (or a function returning it, called when first needed); None =
        loaded from *model_path* now."""
        from src.core.special import SKY, SkyModel, Special

        self.recipe, self.model_path, self.sam3_model, self.device, self.log = r, model_path, sam3_model, device, log
        self._engine, self._sam2_engine, self.sam2_model = engine, sam2_engine, sam2_model
        self.color = r.color
        self.eng = None
        self._sp = Special.new(SKY).with_params(threshold=r.threshold, grow=r.grow, top_only=float(r.top_only),
                                                refine=float(r.refine))
        self._model = SkyModel(model_path) if model is None else model
        self._load = threading.Lock()

    def settings(self) -> dict:
        """What a run's report keeps of the recipe (the ``sky`` command's ``settings``, as before p197)."""
        from src.core.refine import OUTSIDE_TREES, SKY_FLOATERS, SKY_WIRES
        from src.core.sky_sam2 import SAM2_TILES

        r, color = self.recipe, self.recipe.color
        return {
            "threshold": r.threshold, "grow": r.grow, "top_only": r.top_only, "refine": r.refine,
            "full_resolution_edges": r.edges, "max_side": r.max_side, "model_input": r.model_input,
            "model": str(self.model_path),
            "by_color": color,
            "sam2": {**SAM2_TILES, "model": self.sam2_model.name if self.sam2_model else None, "device": self.device}
            if color is not None else None,
            "auto_blue": None, "auto_rules": None,
            "remove": {"labels": list(r.remove_labels), "threshold": r.remove_threshold, "model": str(self.sam3_model)}
            if r.remove_labels else None,
            "sam3_sky": {"shrink": r.sam3_sky, "threshold": r.sam3_sky_threshold, "model": str(self.sam3_model)}
            if r.sam3_sky > 0 else None,
            "floaters": dict(SKY_FLOATERS) if color is not None and r.floaters else None,
            "outside_trees": {**OUTSIDE_TREES, "far": r.outside_trees, "labels": list(OUTSIDE_TREES["labels"]),
                              "model": str(self.sam3_model)} if r.outside_trees > 0 else None,
            "wires": {**SKY_WIRES, "grow": r.wires} if r.wires > 0 else None,
            "recipe": {"name": r.name, "fingerprint": fingerprint(
                r, [p for p in (self.model_path, self.sam2_model if color is not None else None,
                                self.sam3_model if r.sam3 else None) if p is not None])},
        }

    def model_mask(self, rgb: np.ndarray) -> np.ndarray:
        """The sky model's mask of *rgb* at full size (its edge decided again there, with ``edges``)."""
        from src.core.sky_edges import sky_edges
        from src.core.special import sky_maps, sky_mask
        from src.engine.imageio import resize_mask, to_working

        r = self.recipe
        with self._load:
            if callable(self._model) and not hasattr(self._model, "probability"):
                self._model = self._model()
        prob, refined = sky_maps(self._model, to_working(rgb, r.max_side), side=r.model_input)
        m = sky_mask(refined if r.refine else prob, self._sp)
        return sky_edges(m, rgb) if r.edges else resize_mask(m, rgb.shape[:2])

    def prepare(self, images, keys: Sequence[str], settings: dict, load: bool = True, progress=None,
                cancelled=None) -> None:
        """Once for the dataset of *keys* under *images* (a folder, or a function reading a key's RGB): the By Color
        rules (written to *settings*), then the engines (*load* False: none, when no image is left to make).
        p218: *progress* and *cancelled* for the automatic rules' colors (see :func:`auto_rules`)."""
        r = self.recipe
        if self.color is not None and r.auto_rules:
            self.color = auto_rules(images, keys, self.color, self.model_mask, settings, self.log, progress,
                                    cancelled)
        elif self.color is not None and r.auto_blue:
            self.color = auto_blue(images, keys, self.color, self.model_mask, settings, self.log)
        if not load:
            return
        if r.sam3:  # one engine for all: SAM3 and SAM2 share it
            t = time.time()
            self.eng = self._engine(self.sam3_model, self.device)
            if self.color is not None:
                self.eng.load_sam2()
            what = ([f"sky shrunk {r.sam3_sky} px added"] if r.sam3_sky > 0 else []) + (
                [f"pieces over {r.outside_trees} px out of the trees taken out"] if r.outside_trees > 0 else []) + (
                [f"removing {'; '.join(r.removing)}"] if r.removing else [])
            self.log(f"SAM3 on {self.eng.device} ({time.time() - t:.0f} s: {', '.join(what)})")
        elif self.color is not None:
            self.eng = self._sam2_engine(self.device)

    def use(self, engine) -> None:
        """An engine loaded by the caller (the app's SAM2) instead of the ones *prepare* loads."""
        self.eng = engine

    def first(self, rgb: np.ndarray, model_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """The recipe's steps before the GPU, on the CPU (p226: a batch makes them for the next frames on other
        threads while this one is on the GPU; the same pixels): (the model's full-size mask, By Color twice on it
        or None without By Color). *model_mask* as in :meth:`make`."""
        from src.core.sky_sam2 import by_color_twice

        full = self.model_mask(rgb) if model_mask is None else model_mask.copy()
        return full, (by_color_twice(full, rgb, self.color) if self.color is not None else None)

    def make(self, rgb: np.ndarray, model_mask: Optional[np.ndarray] = None,
             first: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
             found: Optional[List[np.ndarray]] = None) -> Tuple[np.ndarray, dict]:
        """*rgb*'s sky (True = sky) at full size and what to note: every step of the recipe, in its order.
        *model_mask*: the model's full-size mask made already (the app keeps the model's map), else made here;
        *first*: :meth:`first` of *rgb* made already; *found*: :func:`sam3_found` for :meth:`sam3_groups` made
        already (p248, ``run``'s SAM3 pass), else SAM3 runs here."""
        from src.core.refine import (OUTSIDE_TREES, SKY_FLOATERS, SKY_WIRES, far_outside_trees, sky_floaters,
                                     sky_scale, sky_wires)
        from src.core.sky_sam2 import finish_sky, sam2_tiles, sam2_tiles_at

        r, color, eng = self.recipe, self.color, self.eng
        note = {}
        if first is not None:
            full, colored = first
            if color is not None:  # finish_sky, its CPU part made ahead
                full, note["sam2_clicks"] = sam2_tiles(eng, rgb, colored, full, **sam2_tiles_at(sky_scale(rgb.shape)))
        else:
            full = self.model_mask(rgb) if model_mask is None else model_mask.copy()
            if color is not None:
                full, note["sam2_clicks"] = finish_sky(full, rgb, color, False, eng)
        remove = r.removing
        groups = self.sam3_groups()
        if found is None:
            found = sam3_found(eng, rgb, groups, r.max_side) if groups else []  # one SAM3 pass for all (p179)
        s = sky_scale(rgb.shape)  # p196: the px values are for a 3840 px frame
        if s != 1:
            note["px_scale"] = round(s, 4)
        if r.sam3_sky > 0:
            k = 2 * max(1, round(r.sam3_sky * s)) + 1
            sky3 = cv2.erode(found[0].astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            note["sam3_sky_added"] = round(float((sky3 & ~full).mean()), 4)
            full |= sky3
        if color is not None and r.floaters:
            fill = sky_floaters(full, rgb, **SKY_FLOATERS)
            note["floaters_filled"] = int(fill.sum())
            full |= fill
        if r.outside_trees > 0:
            out = far_outside_trees(full, found[1 if r.sam3_sky > 0 else 0], r.outside_trees, OUTSIDE_TREES["grow"])
            note["outside_trees_removed"] = int(out.sum())
            full &= ~out
        if r.wires > 0:  # p249
            wire = sky_wires(full, rgb, r.wires, **SKY_WIRES)
            note["wires_removed"] = round(float(wire.mean()), 4)
            full &= ~wire
        if remove:
            note["removed"] = round(float((full & found[-1]).mean()), 4)
            full &= ~found[-1]
        return full, {"sky": round(float(full.mean()), 4), **note}

    def sam3_groups(self) -> List[Tuple[List[str], float]]:
        """What the recipe asks SAM3 for, as (labels, score to keep), in :meth:`make`'s order; [] = no SAM3."""
        from src.core.refine import OUTSIDE_TREES

        r = self.recipe
        return ([(["sky"], r.sam3_sky_threshold)] if r.sam3_sky > 0 else []) + (
            [(list(OUTSIDE_TREES["labels"]), OUTSIDE_TREES["threshold"])] if r.outside_trees > 0 else []) + (
            [(list(r.removing), r.remove_threshold)] if r.removing else [])

    def release(self) -> None:
        if self.eng is not None and hasattr(self.eng, "release"):
            self.eng.release()


def sam3_found(eng, rgb: np.ndarray, groups: Sequence[Tuple[Sequence[str], float]], max_side: int) -> List[np.ndarray]:
    """What SAM3 finds in *rgb* (at *max_side*) for each group of (labels, score to keep), at full size: one
    pass over all the labels, so the image is encoded once (p179: SAM3 sky and --remove-labels together)."""
    from src.engine.imageio import resize_mask

    return [resize_mask(m, rgb.shape[:2]) for m in sam3_work(eng, rgb, groups, max_side)]


def sam3_work(eng, rgb: np.ndarray, groups: Sequence[Tuple[Sequence[str], float]], max_side: int) -> List[np.ndarray]:
    """:func:`sam3_found` at the working size (p248: ``run`` keeps them small from its SAM3 pass to the rest)."""
    from src.core.people import people_mask
    from src.engine.imageio import to_working

    work = to_working(rgb, max_side)
    labels = list(dict.fromkeys(t for g, _ in groups for t in g))
    dets = eng.detect_many(work, labels)
    return [people_mask(dets, work.shape[:2], g, (), th, 0, 0) for g, th in groups]


def reader(images) -> Callable[[str], np.ndarray]:
    """A key's RGB: *images* is a folder or that function already."""
    if callable(images):
        return images
    from src.engine.imageio import read_rgb

    return lambda key: read_rgb(Path(images) / key)


def frames(images, keys: Sequence[str], count: int, what: str, log=print) -> Iterator[Tuple[str, np.ndarray]]:
    """(key, RGB) of *count* frames spread over *keys* (all of them, done or not, so a resumed run picks the
    same); one that fails to read is skipped (and reported by the run)."""
    from src.core.sky_blue import sample_frames

    read = reader(images)
    for key in [keys[i] for i in sample_frames(len(keys), count)]:
        try:
            yield key, read(key)
        except Exception as e:
            log(f"{what}: {key} skipped ({type(e).__name__})")


def auto_rules(images, keys: Sequence[str], color: dict, model_mask, settings: dict, log=print, progress=None,
               cancelled=None) -> dict:
    """*color* with its brightness range and colors picked from this dataset (p167); written to *settings*
    ``auto_rules``. p218: *progress(i, most)* when the frames are read (0) and after each color tried,
    *cancelled* asked before each color (src/core/sky_auto.py ``pick_colors``: True raises ``Stopped``)."""
    from src.core.sky_auto import SKY_AUTO, auto_color, frame_data

    k = SKY_AUTO
    t = time.time()
    chosen, data = [], []
    for key, rgb in frames(images, keys, k["frames"], "auto rules", log):
        chosen.append(key)
        data.append(frame_data(rgb[..., :3], model_mask(rgb), k["band"], k["sure"], k["smooth"], k["every"]))
    if not data:
        return color
    if progress is not None:
        progress(0, k["most"])
    out, found = auto_color(color, data, k, progress, cancelled)
    settings["auto_rules"] = {**k, "from": chosen, **found}
    log(f"auto rules: brightness {found['brightness']} (curve {found['knee']}), {len(out['color_samples'])} "
        f"color(s) {out['color_samples']} tolerances {out['color_tols']}, from {len(chosen)} frame(s), "
        f"{time.time() - t:.0f}s")
    return out


def auto_blue(images, keys: Sequence[str], color: dict, model_mask, settings: dict, log=print) -> dict:
    """*color* with this dataset's saturated sky blues added (p167): picked from the sure sky of a few frames spread
    over *keys* (all of them, done or not, so a resumed run picks the same); written to *settings* ``auto_blue``."""
    from src.core.refine import color_settings, range_selection
    from src.core.sky_blue import SKY_BLUES, pick_blues, sample_frames, sure_pixels

    k = SKY_BLUES
    by_color = color_settings(color)
    chosen = [keys[i] for i in sample_frames(len(keys), k["frames"])]
    t = time.time()
    read = reader(images)

    def sure():
        for key in chosen:
            try:
                rgb = read(key)
            except Exception as e:  # the frame itself fails (and is reported) in the run
                log(f"auto blue: {key} skipped ({type(e).__name__})")
                continue
            yield sure_pixels(rgb, model_mask(rgb), range_selection(rgb, by_color), k["sure"], k["smooth"],
                              k["every"])

    added, found = pick_blues(sure(), by_color.get("color_tol", 20), k["chroma"], k["share"], k["most"],
                              k["tree_hit"])
    settings["auto_blue"] = {**k, "from": chosen, "added": added, **found}
    log(f"auto blue: {len(added)} sky blue(s) added from {len(chosen)} frame(s), "
        f"{100 * found['left']:.1f} % of the sure saturated sky left uncovered, {time.time() - t:.0f}s")
    if not added:
        return color
    return dict(color, color_samples=[list(c) for c in color.get("color_samples", ())] + added)
