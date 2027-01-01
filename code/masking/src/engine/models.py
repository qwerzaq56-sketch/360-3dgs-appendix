"""Every GPU model of one process, loaded once and kept until :meth:`Models.close` (p247, plan gpumodels.html).

The rule : a step that needs a model
asks a :class:`Models` for it and never builds one itself, so a batch of steps and datasets loads each model once.
A new model is one more method here and its constructor's name in the rule test."""

import gc
import time
from pathlib import Path
from typing import Callable, Dict, Optional

VIDEO_ROOM_GB = 2.0  # free GPU memory SAM2 propagation wants next to SAM3; less: SAM3 is let go first (as before p247)


class Models:
    """The engines a batch asks for, made by the loaders given (so a test passes fakes):
    *sam3*() an engine with SAM3 loaded (SAM2 image loads on it: ``load_sam2``), *sam2*() an engine with SAM2 image
    alone, *video*() a SAM2 video predictor. *free_gb*() the free GPU memory (None: no GPU, nothing let go).
    ``loads`` counts what was really loaded, by name."""

    def __init__(self, sam3: Callable[[], object], sam2: Callable[[], object], video: Callable[[], object],
                 free_gb: Callable[[], Optional[float]] = lambda: None, log: Callable[[str], None] = print):
        self._make = {"sam3": sam3, "sam2": sam2, "video": video}
        self.free_gb, self.log = free_gb, log
        self.loads: Dict[str, int] = {}
        self._eng = None
        self._eng_sam3 = False  # the engine has SAM3 (else SAM2 image alone)
        self._video = None
        self._sky: Dict[str, object] = {}

    def _load(self, name: str, what: str):
        t = time.time()
        made = self._make[name]()
        self.loads[name] = self.loads.get(name, 0) + 1
        self.log(f"{what} loaded on {getattr(made, 'device', '?')} in {time.time() - t:.0f} s")
        return made

    def _short(self, need: float) -> Optional[float]:
        free = self.free_gb()
        return free if free is not None and free < need else None

    def sam3(self):
        """The engine with SAM3; SAM2 image shares it (``load_sam2`` on it, or :meth:`sam2`)."""
        if self._eng is None or not self._eng_sam3:
            had_sam2 = self._eng is not None
            self._drop_engine()
            if self._video is not None:  # reloads in about 1 s; kept, a SAM3 sky step ran 9x slower on 8 GB (p247)
                self.log("SAM2 video model let go to make room for SAM3")
                self._drop_video()
            self._eng, self._eng_sam3 = self._load("sam3", "SAM3"), True
            if had_sam2 and hasattr(self._eng, "load_sam2"):
                self._eng.load_sam2()
        return self._eng

    def sam2(self):
        """An engine with SAM2 image: the SAM3 engine when there is one."""
        if self._eng is None:
            self._eng, self._eng_sam3 = self._load("sam2", "SAM2"), False
        elif hasattr(self._eng, "load_sam2"):
            self._eng.load_sam2()  # loads once
        return self._eng

    def video(self):
        """The SAM2 video predictor, for :func:`src.engine.video.propagate` (``predictor=models.video``)."""
        if self._video is None:
            free = self._short(VIDEO_ROOM_GB) if self._eng is not None else None
            if free is not None:
                self.log(f"only {free:.1f} GB of GPU memory free: SAM3 let go before SAM2 propagation "
                         "(loaded again when a step needs it)")
                self._drop_engine()
            self._video = self._load("video", "SAM2 video model")
        return self._video

    def sky(self, path: Path):
        """The sky model of *path* (onnx, on the CPU)."""
        from src.core import special

        key = str(path)
        if key not in self._sky:
            self._sky[key] = special.SkyModel(path)
            self.loads["sky"] = self.loads.get("sky", 0) + 1
        return self._sky[key]

    def _drop_engine(self) -> None:
        if self._eng is not None and hasattr(self._eng, "release"):
            self._eng.release()
        self._eng, self._eng_sam3 = None, False

    def _drop_video(self) -> None:
        self._video = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def close(self) -> None:
        """Every model let go (the end of the batch)."""
        self._drop_engine()
        if self._video is not None:
            self._drop_video()
        self._sky.clear()

    def __enter__(self) -> "Models":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
