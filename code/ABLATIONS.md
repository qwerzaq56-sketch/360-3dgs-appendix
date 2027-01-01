# Ablations and other starting points

All start from C3 and change one thing. `run_recipe.py` skips a stage whose result is in the run folder, so a
replaced file is put there before the training. `<frames>`, `<views.txt>`: the frames and the test view list.

| run | what changes | scenes |
|---|---|---|
| A1 | depth points not checked against neighbouring views | 0022 |
| A2 | training panorama with grey under the horizon | 0022 |
| A3 | COLMAP MVS points in place of the depth points | 0022 |
| A4 | no normal and depth supervision | 0022 |
| A6 | RoMa points in place of the depth points | 0022, 0015 |
| E4 | C0's data, the public trainer with its own floater suppression | 0022 |

The paper's 0022 runs take the `black pole` masks (`recipes/C3-pole.toml`): adopt them as in the main README, or
add the same `[masks]` lines to the recipe.

## A1, A4

```
python run_recipe.py <frames> --recipe A1 --out runs/A1 --holdout <views.txt>
python run_recipe.py <frames> --recipe A4 --out runs/A4 --holdout <views.txt>
```

A4 sets the two weights to 0. The paper's run told the trainer not to load the maps
(`--load-normals 0 --load-depths 0`), which should come to the same.

## A2

```
python run_recipe.py <frames> --recipe C3 --out runs/A2 --holdout <views.txt> --until pano
cp runs/A2/sky_pano/sky_pano.jpg runs/A2/sky_pano/sky_pano_train.jpg
python run_recipe.py <frames> --recipe C3 --out runs/A2 --holdout <views.txt>
```

## A3, A6

```
python run_recipe.py <frames> --recipe C3 --out runs/A3 --holdout <views.txt> --until pano
python seed_from_points.py runs/A3 <points.ply>
python run_recipe.py <frames> --recipe C3 --out runs/A3 --holdout <views.txt>
```

`<points.ply>` for A3: COLMAP 4.2.0, the commands in `ospc/README.md` ("MVS starting points").

`<points.ply>` for A6: the public Spirula 2026.11.12, which matches with RoMa v2 and triangulates with the SfM cameras:

```
spirula dense runs/A6/train_dataset --preset balanced --checkpoint <romav2.0.1.pt>
```

It writes `dense/roma.ply`. The test views are not in `train_dataset`'s model, so they give no points.

## E4

The public Spirula 2026.11.12 with its `360-camera` defaults (floater suppression included), on C0's dataset:

```
spirula train 360-camera --data runs/C0/train_dataset --num-iterations 30000 --cap-max 2000000 \
    --train-resolution-divisor 1.3 --output-dir-prefix runs/E4 --output-dir-name train
```

## Checked

On 0022, from the paper's training dataset and dense points, `seed.ply` is the paper's file, byte for byte.
The paper made these points from the dataset with the earlier, fixed-picture stick masks (`masks_fixed_stick/` in the
data release); with the `black pole` masks the numbers differ.

| run | points |
|---|---|
| C3 | 258,771 |
| A1 | 398,410 |
| A3 | 412,331 |
| A6 | 349,652 |

The dense matching, MVS and the trainings were not run again with this copy.
