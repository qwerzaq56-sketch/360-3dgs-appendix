"""SAM2 video propagation over a range of an image sequence."""

from __future__ import annotations

import contextlib
import gc
import tempfile
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch

from src.core.propagation import PropagationPlan
from src.engine.imageio import read_rgb, resize_mask, to_working
from src.logging_config import get_logger

logger = get_logger(__name__)

ProgressFn = Callable[[str, int, int], None]  # (phase, done, total)


def video_predictor(sam2_ckpt: str, device: str = "cuda"):
    """A SAM2 video predictor (made by :class:`src.engine.models.Models`, kept for a batch: p247)."""
    from sam2.build_sam import build_sam2_video_predictor

    from src.sam2.config import cfg_for_ckpt

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return build_sam2_video_predictor(cfg_for_ckpt(sam2_ckpt), sam2_ckpt, device=device)


def propagate(
    sam2_ckpt: str,
    image_paths: List[Path],
    plan: PropagationPlan,
    seeds: Dict[int, np.ndarray],
    max_side: int,
    device: str = "cuda",
    cancel: Optional[Callable[[], bool]] = None,
    progress: Optional[ProgressFn] = None,
    scores: Optional[Dict[int, Dict[int, float]]] = None,
    predictor: Optional[Callable[[], object]] = None,
    view=None,
) -> Iterator[Tuple[int, Dict[int, np.ndarray]]]:
    """Propagate each seed mask (obj_id -> bool mask on ``plan.current``) through the plan's frames.

    Yields ``(sequence_index, {obj_id: bool mask at that image's working size})``
    for every target frame, backward pass first, then forward. The current
    frame is never yielded.

    *scores* (a dict, filled as frames are yielded): ``{sequence_index: {obj_id: object score}}``, SAM2's
    belief that the object is in that frame (the sigmoid of its object score logit; at 0.5 or below the mask
    is empty). p153: a low one is a propagation warning (:data:`src.core.propagation.LOW_SCORE`).

    *predictor* (p247): a function returning the SAM2 video predictor a batch keeps (``Models.video``); None =
    one made here and let go at the end.

    *view* (p269, :func:`src.core.region_view.region_view`): SAM2 sees only that view of each frame (a region cut
    out, or a pinhole of a 360 frame) at working size, taken from the original; the masks yielded are still at
    the frame's working size, False outside what the view sees.

    SAM2's video loader only reads a folder of numbered JPEGs, so the frames in
    the plan's window are written there at working resolution. Copies are used
    instead of symlinks, which need admin/Developer Mode on Windows.
    """
    if not seeds:
        raise ValueError("No objects to propagate.")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    seq = plan.sequence  # the frames, in order; the model sees them as one video
    total = len(plan.targets)
    cancelled = lambda: bool(cancel and cancel())  # noqa: E731

    with tempfile.TemporaryDirectory(prefix="sms_video_") as tmp:
        sizes: Dict[int, Tuple[int, int]] = {}
        for n, idx in enumerate(seq):
            if cancelled():
                return
            full = read_rgb(image_paths[idx])
            img = to_working(full, max_side)
            sizes[idx] = img.shape[:2]
            if view is not None:
                img = view.view(full, max_side)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise IOError(f"JPEG encode failed: {image_paths[idx]}")
            buf.tofile(str(Path(tmp) / f"{n:05d}.jpg"))
            if progress:
                progress("Preparing frames", n + 1, len(seq))

        if progress:
            progress("Loading SAM2 video model", 0, 0)
        model = video_predictor(sam2_ckpt, device) if predictor is None else predictor()
        state = None
        try:
            state = model.init_state(video_path=tmp, offload_video_to_cpu=True)
            rel_cur = seq.index(plan.current)
            for oid, m in seeds.items():
                if view is not None:
                    m = view.view(np.asarray(m, dtype=bool), max_side)
                model.add_new_mask(state, frame_idx=rel_cur, obj_id=int(oid), mask=torch.from_numpy(np.asarray(m, dtype=bool)))

            done = 0
            for phase, targets, reverse in (("Backward", plan.backward, True), ("Forward", plan.forward, False)):
                if not targets or cancelled():
                    continue
                if progress:
                    progress(phase, done, total)
                stream = model.propagate_in_video(
                    state, start_frame_idx=rel_cur, max_frame_num_to_track=len(targets), reverse=reverse
                )
                for rel_idx, obj_ids, video_masks in stream:
                    if cancelled():
                        return
                    idx = seq[rel_idx]
                    if idx == plan.current:
                        continue
                    out = {}
                    for j, oid in enumerate(obj_ids):
                        m = (video_masks[j, 0] > 0.0).cpu().numpy()
                        out[int(oid)] = view.back(m, sizes[idx]) if view is not None else resize_mask(m, sizes[idx])
                    if scores is not None:
                        scores[idx] = object_scores(state, rel_idx, obj_ids)
                    done += 1
                    if progress:
                        progress(phase, done, total)
                    yield idx, out
        finally:
            del model  # a batch's (*predictor*) stays loaded in its Models
            with contextlib.suppress(Exception):
                del state
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def object_scores(state: dict, rel_idx: int, obj_ids) -> Dict[int, float]:
    """Each object's score on video frame *rel_idx*, read from the predictor's state; objects without one
    (a SAM2 build that does not keep it) are left out."""
    out = {}
    for oid in obj_ids:
        try:
            per = state["output_dict_per_obj"][state["obj_id_to_idx"][oid]]
            frame = per["non_cond_frame_outputs"].get(rel_idx) or per["cond_frame_outputs"].get(rel_idx)
            out[int(oid)] = float(torch.sigmoid(frame["object_score_logits"].float()).max())
        except (KeyError, TypeError, AttributeError, RuntimeError):
            continue
    return out
