# Sky background and depth starting points for 360 Gaussian splatting

Code for the paper's experiments: one recipe per condition, from the frames of a dual-fisheye 360 camera to a
trained splat, and the evaluation, including OSPC (`ospc/`).

This copy is anonymous for review: names of the authors' own tools are replaced by plain words ("the masking tool",
"the batch tool") in comments, help texts and a few printed strings. The code itself is as it ran (`CHECKS.md`).

| recipe | what it adds | SfM points the training starts from |
|---|---|---|
| `C0` | nothing (baseline) | all |
| `C1` | fixed sky background (sky panorama behind the scene in training) | without the sky points |
| `C2` | depth starting points | without the points under the ground, plus depth points |
| `C3` | both | without sky points and points under the ground, plus depth points |

All four share the masks, the SfM model, the normal and depth maps and the training settings
(`recipes/common.toml`); each recipe file lists only what it turns on.

```
python run_recipe.py <frames> --recipe C3 --out runs/C3 --holdout test_views.txt
```

`<frames>` holds `cam0/` and `cam1/`, the two lenses' frames taken at the same times (a video works too:
`spirula sam extract` takes every 12th frame of each lens). The run folder ends with `train/.../splat.ply`.

## Stages

| stage | what | code |
|---|---|---|
| frames | frames from a video (or the folder given) | `spirula sam extract` |
| masks | people, selfie stick and lens edge (black = ignored); sky (white = sky) | `masking/` |
| sfm | camera poses and SfM points (rig of the two lenses, thin-prism fisheye) | `spirula sfm auto` |
| geometry | normal and depth maps per frame (MoGe-2) | `spirula geometry --depth` |
| skypts | drop SfM points seen as sky in more than half of their views (C1, C3) | `pipeline/sky/filter_sky_points.py` |
| groundpts | drop SfM points under the walked floor: camera-height floor, then the depth-map rule (C2, C3) | `pipeline/sky/filter_ground_points.py`, `pipeline/sb/depthcut.py` |
| dataset | training dataset: frames, masks, maps, the cut model without the test views | `pipeline/stages.py` |
| pano | sky panorama from the sky pixels of all frames, LaMa for the part no frame saw; the training background keeps only the seen sky (the rest in its mean colour) (C1, C3) | `pipeline/sky/sky_panorama.py`, `stages.write_train_pano` |
| seed | depth points cast from the depth maps, kept where neighbouring views agree (C2, C3) | `pipeline/seed_depth.py` |
| train | 30,000 steps, normal and depth supervision from step 15,000, cap 2 M splats | `spirula train` |

The ablations and the other starting points (MVS, RoMa) are in `ABLATIONS.md`.

Each stage is skipped when its result is in the run folder. `--redo <stage>` makes it and the later ones again,
`--until <stage>` stops after it, `--adopt sfm=<sparse/0>` (also `frames`, `masks`, `masks_sfm`, `sky_masks`,
`geometry`) uses a result made elsewhere. The command lines each stage ran are in `<run>/logs/`.

## Same as the paper's runs

The paper's runs were made with the authors' tools (a masking tool, and a batch tool for the rest). The
code here is the code of those tools for the same steps, with the same values:

- `masking/` is the masking tool v0.7.15's command line (Apache-2.0, see `masking/NOTICE`).
- `pipeline/sky/` and `pipeline/sb/` are the batch tool's files as they ran (comments aside).
- `pipeline/seed_depth.py` is the paper's depth-seed script with the branches it did not use taken out.

Checked on the paper's scene 0022, from the same inputs:

| stage | result |
|---|---|
| sfm | not the same: the fork registers 186 of the 188 frames of 0022 (the paper's model: 188); the poses it finds agree with the paper's to 0.04 % of the scene size and 0.04 deg. The two it misses are test views, so to score against the paper's test set, adopt the paper's SfM model (`--adopt sfm=`) |
| geometry | the same normal and depth maps, byte for byte, from the paper's SfM model (`CHECKS.md`) |
| skypts, groundpts, dataset, seed (all four recipes) | the same files, byte for byte (`CHECKS.md`) |
| pano | the same panorama, training background and LaMa mask, byte for byte; the same orientation (`CHECKS.md`) |
| masks | sky: the same pixels in all 522 frames of scene 0015 and all 188 of 0022; people, selfie stick, lens: the same pixels on the frames tried (4); the re-made 0022 masks (`black pole` stick): all 188 frames the same, byte for byte |
| eval | test views, splat numbers, the shell reference and split, the paired comparison table the same; scores the same except LPIPS past the 8th significant digit; the render the same but for a few pixels off by 1-2 of 255, its scores equal to about 7 significant digits (`CHECKS.md`) |
| train | not compared file to file (the GPU training is not run in a deterministic mode). A full 30,000-step run of `recipes/C3-pole.toml` on 0022, paired with the paper's C3 run on the 24 test views: PSNR +0.016 dB, LPIPS and SSIM unchanged to 4 decimals, no interval without 0 except the sky leak's (+0.0002) (`CHECKS.md`). |

The masks: `recipes/common.toml` makes them with the fixed stick picture, as the paper's first runs did. The
paper's 0022 runs were trained again with the stick found as `black pole` (`masking/README.md`); for those, run a
recipe that changes only the preset (e.g. `recipes/C3-pole.toml`; `base` is relative to the file's folder):

```toml
base = "C3.toml"
[masks]
preset = "presets/osmo360-selfie-stick-pole.json"
```

## Tools not in this repository

- **Spirula** (the trainer, SfM, the maps): the authors' fork of Spirula, as patches on its public
  v2026.10.6 in `trainer/` (how to apply them: `trainer/README.md`).
  `ospc/` needs its `render --depth 1` and `render --splat-weights`, two additions made after the training commit;
  they do not touch the training.
  The SfM in the paper ran with an earlier build of Spirula (6 commits after its v2026.9.30 tag, `fefec094`).
- **Model weights for the masks** (SAM 3, SAM 2.1 tiny, the sky segmenter): where to get them and their licenses
  are in `masking/README.md`; its Python packages are in `masking/requirements.txt`.
- **IOPaint** for LaMa (`pip install iopaint`): the panorama's unseen sky. Without it the panorama is not the
  paper's.
- Export to a compressed splat and a skybox for viewers was made with the authors' viewer tool and is not part of
  this code; the trained `splat.ply` and `sky_pano/` are what the paper evaluates.

Fill in `tools.toml` from `tools.example.toml`. Python packages: `requirements.txt`. The scripts in
`pipeline/sky/` import their neighbours, so run them as files (`python pipeline/sky/sky_panorama.py ...`, not
with `python -I`); `run_recipe.py` does that.

## Evaluation

`eval/`: `eval_views.py` makes the test views (cube faces of the held-out frames), `eval_render.py` renders a run
from them, `eval_metrics.py` scores the renders, `eval_compare.py` pairs two conditions with confidence intervals,
`eval_splats.py` and `eval_shell.py` measure the splats, `sky_truth.py` scores sky masks against hand-drawn ones.
Each file's docstring gives its usage.

`ospc/`: off-surface parallax contribution (OSPC, the paper's equation 1) for the sky and the ground, its maps, and
the ground reference surface. Steps and commands: `ospc/README.md`.

## License

GPL-3.0 (`LICENSE`), except `masking/` (Apache-2.0, `masking/LICENSE`).
