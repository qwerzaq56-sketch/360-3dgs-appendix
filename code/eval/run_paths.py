"""Where a run's parts are: a recipe run folder (run_recipe.py, has recipe.json) or a batch tool job folder (the
layout the paper's runs were made in)."""
from __future__ import annotations

import json
from pathlib import Path


def run_paths(folder: Path) -> dict:
    """view: the training dataset (sparse/0 without the test views, sky_masks/); sfm: the SfM model, which keeps the
    test views' poses; holdout: the test view list or None; pano_json: the sky panorama's orientation."""
    folder = Path(folder)
    rj = folder / "recipe.json"
    if rj.is_file():
        r = json.loads(rj.read_text(encoding="utf-8"))
        adopt = r.get("adopt") or {}
        return {"view": folder / "train_dataset",
                "sfm": Path(adopt["sfm"]) if "sfm" in adopt else folder / "sfm" / "sparse" / "0",
                "holdout": Path(r["holdout"]) if r.get("holdout") else None,
                "pano_json": folder / "sky_pano" / "sky_pano.json"}
    h = folder / "_work" / "holdout.txt"
    return {"view": folder / "2_pretrain" / "train_dataset",
            "sfm": folder / "1_prepare" / "sfm" / "sparse" / "0",
            "holdout": h if h.is_file() else None,
            "pano_json": folder / "_work" / "sky_pano" / "sky_pano.json"}
