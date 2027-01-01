# Masking (people, lens edge, sky) for 360 dual-fisheye frames

The masks used in the paper (section 3.1), from one command line, no GUI. This is the command line of
the authors' masking tool v0.7.15 (see NOTICE) with its built-in preset `osmo360-selfie-stick`:

- **people**: SAM 3 text prompt `person`, plus `bag`, `cane`, `handcart` where they touch a person; every frame,
  with SAM 2 propagation from every 10th frame added on top (union); grown 2 px.
- **selfie stick**: SAM 3 `black pole`, keeping only the pieces that reach the bottom centre of the frame
  (x within 0.5 ± 0.15 of the width, the bottom 20 % of the height): the stick at any angle, not a lamp post or a
  railing. Not asked on 2:1 panoramas, where the stitch hides the stick.
- **lens edge**: a fixed circle per camera (radius 98 % of the inscribed one, centre offset +0.34 / −3.16 %);
  a tighter centred 95 % circle for SfM in `masks_sfm/`.
- **sky**: the skyseg network (threshold 50), refined at full resolution, By Color rules picked from the data
  (auto), SAM 2 finish, bluish floaters filled; SAM 3 `building` taken out of the sky.

The paper's tables used the earlier selfie-stick handling, a fixed picture of the stick on cam0 (tool v0.7.14,
2026-11-13): `presets/osmo360-selfie-stick-picture.json` with `presets/osmo360-cam0.png` (black = masked). It has
no sky step. On 0015 frames it gives the same masks, pixel for pixel, as tool v0.7.14 and as the paper's mask
folder. The picture covers only the angle it was drawn at; the built-in preset finds the stick at any angle.

On scene 0022 the picture left the stick's shaft above the grip unmasked in some frames, so the paper's 0022 runs
were trained again with masks from `presets/osmo360-selfie-stick-pole.json` (tool v0.7.15, 2026-11-18): the built-in
preset without its sky step. From the paper's 188 frames of 0022 this code gives the same `masks/`,
`masks_sfm/` and `people_masks/` as that run, byte for byte (`../CHECKS.md`).

## Install

Python 3.12 and a CUDA GPU (SAM 3 needs about 5 GB free).

```
pip install torch --index-url https://download.pytorch.org/whl/cu130   # your CUDA
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
pip install "git+https://github.com/facebookresearch/sam3.git@f6e51f59500a87c576c2df2323ce56b9fd7a12de"
```

## Models

Not included. Put them here (or pass `--sam3-model`, `--sky-model`):

```
checkpoints/sam3/sam3.pt
checkpoints/sam2/sam2.1_hiera_tiny.pt
checkpoints/sky/skyseg.onnx
```

| file | where | license |
|---|---|---|
| `sam3.pt` | https://huggingface.co/facebook/sam3 (access must be requested) | SAM License (Meta) |
| `sam2.1_hiera_tiny.pt` | https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt | Apache-2.0 (SAM 2) |
| `skyseg.onnx` | https://huggingface.co/JianyuanWang/skyseg, from https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing | MIT |

The SAM 2 / SAM 3 code installed above carries the same licenses (SAM 2 also BSD-3-Clause for its `cctorch` part).

## Run

From this folder:

```
python -m src.cli run <frames> --recursive --preset osmo360-selfie-stick --out <scene>
```

The paper's masks (fixed stick picture, no sky):

```
python -m src.cli run <frames> --recursive --preset presets/osmo360-selfie-stick-picture.json --out <scene>
```

The paper's re-made 0022 masks (stick found as `black pole`, no sky):

```
python -m src.cli run <frames> --recursive --preset presets/osmo360-selfie-stick-pole.json --out <scene>
```

The paper's sky masks (a separate sky-only run, as the paper made them):

```
python -m src.cli run <frames> --recursive --preset presets/osmo360-sky-paper.json --out <scene>
```

Its By Color rules are picked from the frames given, so run it on the whole frame set to get the paper's masks
(on 4 frames alone they differ by 0.3-0.4 % of the pixels; the code gives the same pixels as tool v0.7.14).

Run these from this folder (the picture path is relative to it). `<frames>` holds the camera folders (`cam0/`, `cam1/`, kept under `--recursive`). Into `<scene>`:

- `masks/`: black = ignored in training (people, stick, then the lens edge); `people_masks/`: the people step alone
- `masks_sfm/`: the same with the tighter SfM circle
- `sky_masks/`: white = sky

Names are COLMAP's (`00011.jpg.png`); `--names stem` gives `00011.png`. Masks already there stop the run
(`--skip-existing`, `--overwrite`). The single steps are `python -m src.cli person|lens|sky ...`; `--help` on each.
`python -m src.cli preset show osmo360-selfie-stick` prints the preset; the file is
`src/batchmask/builtin/osmo360-selfie-stick.json`.
