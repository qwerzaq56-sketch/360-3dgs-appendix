# Checks against the paper's runs

Scene 0022 (188 frames, 24 test views), each recipe run with the paper run's own inputs adopted
(`--adopt frames= masks= sky_masks= sfm= geometry=`), then each output file compared with the paper run's by MD5.

| recipe | stage | file | result |
|---|---|---|---|
| C0 | dataset | `train_dataset/sparse/0/` cameras, images (164), points3D (71,413); no `sky_masks/` | same |
| C1 | skypts, dataset | `points/sky/sparse/0/points3D.bin`, `train_dataset/sparse/0/` (71,286 points); `sky_masks/` in | same |
| C3 | skypts | `points/sky/sparse/0/points3D.bin` (71,286 points) | same |
| C3 | groundpts | `points/ground/sparse/0/points3D.bin` (71,168 points) | same |
| C3 | dataset | `train_dataset/sparse/0/` cameras, images (164), points3D (71,042) | same |
| C3 | seed | `seed/seed.ply` (258,771 points) | same |
| C3 | pano | `sky_pano/sky_pano.jpg`, `sky_pano_train.jpg`, `inpaint_mask.png` (paper: run C1's) | same |
| C3 | pano | `sky_pano/sky_pano.json` | `up`, `forward` the same; only the `frame` path and the `note` text differ |
| C2 | dataset | `train_dataset/sparse/0/` cameras, images (164), points3D (71,168) | same |
| all | masks (sky) | 0015, all 522 frames (cam0 / cam1 261 each), `presets/osmo360-sky-paper.json` | the same pixels in every frame |
| all | masks (sky) | 0022, all 188 frames (cam0 / cam1 94 each), `presets/osmo360-sky-paper.json`, 1,193 s | the same pixels in every frame as run C1's `sky_masks` |
| all | masks (people, stick, lens) | 0015, 4 frames, `presets/osmo360-selfie-stick-picture.json` | the same pixels |
| all | masks (people, stick, lens) | 0022, all 188 frames (cam0 / cam1 94 each), `presets/osmo360-selfie-stick-pole.json`, 647 s on an RTX 2060 SUPER | `masks/`, `masks_sfm/`, `people_masks/`: all 188 files of each the same, byte for byte, as the paper's re-made 0022 masks (tool p306, 2026-11-18) |
| C3 | train | 1,000 steps from the run above (`--iterations 1000`): `train/step-000001000.ckpt/splat.ply`, 186 s on an RTX 2060 SUPER | trains to the end (not compared file to file) |
| C3-pole | train, eval | 0022, `recipes/C3-pole.toml`, 30,000 steps, `--holdout` the paper's test views; masks, sky masks, SfM model and maps adopted from the paper's run (each checked the same above); seed 258,761 points (the paper's: 258,771, the 10 not looked into); training 5,731 s on an RTX 2060 SUPER; rendered with `eval_render.py`, scored with `eval_metrics.py --lpips`, paired with `eval_compare.py` against the paper's C3 run (A7L) | 24 views, recipe − paper (95 % CI): PSNR keep +0.016 [−0.006, +0.041], PSNR non-sky +0.026 [−0.007, +0.063], SSIM non-sky +0.0000, LPIPS non-sky −0.0000 [−0.0011, +0.0010], sky leak +0.0002 [+0.0001, +0.0003] (the only interval without 0) |
| eval | views | `eval_views.py` on the C3 run folder: 24 test views, 120 faces, 244 image and mask files | same files; `views.json` differs only in the paths and the seconds |
| eval | metrics | `eval_metrics.py --lpips` on the paper's C3 render of those views (120 faces) | PSNR, SSIM, HF, coverage the same; LPIPS differs from the 8th significant digit (CPU torch, float32) |
| eval | splats | `eval_splats.py` on the C3 run folder with the paper's C3 splat (1,996,132) | same numbers (`rho` 0.95492, 933 sky splats, 179,927 unseen) |
| eval | shell ref | `eval_shell.py ref` on the C1 run's `train_dataset` (164 frames, 114,438 voxels) | same arrays as the paper's reference |
| eval | shell split | `eval_shell.py split` with that reference and the paper's C1 splat, `--k 0.1` | `shell.ply` the same file; counts and opacity shares the same |
| C0 | geometry | `spirula geometry --depth` (the fork) with the paper's SfM model adopted, 188 frames, 498 s | `depths/`, `normals/`: all 188 + 188 files the same, byte for byte |
| C0 | sfm | `spirula sfm auto` (the fork, v2026.10.6-12) on the paper's 188 frames with the paper's SfM masks, twice (61 s, 67 s) | 186 of 188 frames registered, 76,960 points (paper: 188, 71,413, made with v2026.9.30-6); not byte-identical between the two runs. Over the 186: camera centres within 0.0004 mean / 0.0040 max of a 1.02 scene radius after a similarity fit, rotations within 0.04 deg mean / 0.12 max, focal lengths within 0.02 %. Not registered: `cam0/01065.jpg`, `cam1/01065.jpg`, both test views (the run's tail growth: 0 of 2) |
| C0 | sfm | the same with release v2026.9.24 | 188 of 188 registered, 11,216 points |
| eval | render | `eval_render.py` on the C3 run folder with the paper's C3 splat (the paper's command but for `--lang en`, the log language, since added) | 51 of 120 colour faces and 53 of 120 alpha faces byte-identical; in the others 14,697 of 72 M colour pixels differ, by at most 2 of 255. Scores of this render vs the paper's: equal to about 7 significant digits (e.g. PSNR keep 22.333056 both) |
| eval | compare | `eval_compare.py` on the paper's C0 and C3 scores of 0022 (14 metrics, 1,000 resamples) | the same table, byte for byte |
| all | imports | every module of `pipeline/`, `eval/`, `run_recipe.py` on Python 3.12 (numpy 2.2.6, opencv 4.12.0) and 3.10 | all import; the four `pipeline/sky/` scripts run as files (they import their neighbours) |
| C2 | seed | `seed/seed.ply` (258,897 points: its own SfM part, the depth part cast with the C3 model) | same |

## OSPC and the reference surface (`ospc/`, scene 0022)

The code of the paper's measurements with the paths made into arguments; compared with the files those measurements left.

| step | file | result |
|---|---|---|
| faces | `mvs_faces.py` on 188 frames: 940 faces, 940 masks, `sparse/` (3 files) | the same, byte for byte |
| CasDiffMVS input | `casdiff_input.py`: 940 `cams/`, `pair.txt`, `index.json` | the same, byte for byte |
| sky pixel masks | `sky_ospc.py masks`, 120 test faces | the same pixels |
| sky score | `sky_ospc.py score`, C0 | every number the same |
| ground score | `ground_ospc.py score --tol cam`, C0-C3 of both scenes and E4 | every number the same as the earlier scores |
| ground score | `ground_ospc.py score` (`--tol hc`, the paper's definition), the same runs | the numbers of the appendix |
| ground render | the fork's `render --splat-weights`, 0022 C3, 120 faces | the same splats, summed weights within 2e-7 |
| e map | `emap.py ply` and `map` with their renders, 0015 C0-C3, one test position | the appendix figure; `ply` now writes a weight map for every view, which the trainer asks for |
| reference depth | `build_reference.py`, 940 faces, from the paper's CasDiffMVS and Solv3R maps | every per-face map the same |
| reference points | `build_reference.py`, one per voxel | 2,167,761 points (paper: 2,167,776); 99 % within 0.02 voxel of a paper point, the farthest 1.0. The paper's 0022 points were made from the maps stored as float16, this script uses them before rounding |
| reference normals | `ref_normals.py` on the paper's points | every array the same (732,361 points) |
| other starting points | `seed_from_points.py` (MVS, RoMa) and `seed_depth.py` with A1's settings, 0022 | the paper's `seed.ply`, byte for byte (`ABLATIONS.md`) |
| sky mask accuracy | `eval/sky_truth.py`, 12 crops, run C1's masks | runs; pooled IoU 0.985 |
| not run here | `casdiff_run.py`, `solv3r_faces.py`, the sky render with depth (GPU) | arguments and paths changed only |

## Anonymous copy

All 71 .py files of the original were compared with this copy (before `seed_from_points.py` and the `min_agree = 0` case were added) as syntax trees, docstrings and comments left out: the same
but for five strings (the tool's name in two texts, a log file name, a report path, an example path in an error message).
