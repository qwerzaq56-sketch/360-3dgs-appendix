# OSPC: off-surface parallax contribution

OSPC = h_c x mean over a region's pixels of e(u) = sum_i w_i(u) c_i, with c_i = |1/r_i - 1/d_i| (the paper, equation 1).
w_i is the rendering weight of splat i at the pixel, r_i its distance, d_i the distance of the surface it should be on.

| region | d_i | file |
|---|---|---|
| sky | infinite, so c_i = 1/r_i | `sky_ospc.py` (also the occluding share, appendix D) |
| ground | the reference surface under the splat | `ground_ospc.py` (also the shares on, in front of and behind the surface, and the empty share) |
| maps of e(u) | both | `emap.py` |

`<run>` is a trained run, `<views>` the output of `eval/eval_views.py`, `<trainer>` the paper's fork of the trainer.
All steps are CPU except the renders, CasDiffMVS, Solv3R and COLMAP's stereo.

## 1. Reference surface for the ground (once per scene)

```
python ospc/mvs_faces.py <frames> <masks> <sparse/0> work/split
colmap image_undistorter --image_path work/split/images --input_path work/split/sparse --output_path work/dense --output_type COLMAP
python ospc/casdiff_input.py <diffmvs repository> work/dense work/mvs
python ospc/casdiff_run.py <diffmvs repository> work/mvs work/casdiff
python ospc/solv3r_faces.py --data work/mvs --out work/solv3r
python ospc/build_reference.py --views <views> --sparse <sparse/0> --sky-masks <sky_masks> --face-masks work/split/masks \
    --mvs work/mvs --casdiff work/casdiff --solv3r work/solv3r --voxel <voxel> --maps work/maps --out work/points
python eval/eval_shell.py ref <train_dataset> work/hc.npz
python ospc/ref_normals.py work/points <train_dataset> work/hc.npz work/ref.npz
```

`eval_shell.py ref` is used only for h_c, the cameras' height above the floor. The voxel sizes of the paper are in
`build_reference.py --help`. The reference is points and normals: a LiDAR scan in the same .npz format can replace it.

## 2. Pixel sets, renders, scores (per trained model)

```
python ospc/sky_ospc.py masks <views> work/masks_sky
python ospc/ground_ospc.py masks work/ref.npz <views> work/masks_gnd

<trainer> render 360-camera --data <views> --load-normals 0 --load-depths 0 --init-ply <run>/splat.ply \
    --out work/r_sky --splat-weights work/masks_sky --depth 1
<trainer> render 360-camera --data <views> --load-normals 0 --load-depths 0 --init-ply <run>/splat.ply \
    --out work/r_gnd --splat-weights work/masks_gnd

python ospc/sky_ospc.py score <views> work/r_sky <run>/splat.ply work/ref.npz work/sky.json
python ospc/ground_ospc.py score work/ref.npz <views> work/r_gnd <run>/splat.ply work/gnd.json --masks work/masks_gnd
```

Leave the sky panorama out of these renders: OSPC counts splats, and the panorama is not one.

## Tolerance

A splat counts as on the ground surface when it is within 0.1 h_c of it (`--tol hc`, the paper's definition).
`--tol cam` uses 0.1 x the distance to the nearest training camera, an earlier definition kept to reproduce earlier
numbers. The two give different values: compare only numbers made with the same setting. The sky has no tolerance.

## MVS starting points (ablation)

After the first two commands above: `colmap patch_match_stereo --workspace_path work/dense
--PatchMatchStereo.max_image_size 1200 --PatchMatchStereo.geom_consistency 1`, then `colmap stereo_fusion
--workspace_path work/dense --input_type geometric --output_path fused.ply --StereoFusion.mask_path work/split/masks`.

## Not included

CasDiffMVS (code and `casdiffmvs_blendmvg.ckpt`), Solv3R and COLMAP: see their own repositories and licenses.
`requirements.txt` in the top folder covers the rest.
