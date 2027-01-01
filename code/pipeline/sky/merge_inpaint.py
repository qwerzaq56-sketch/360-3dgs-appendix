"""Put an AI-inpainted sky back into the panorama made with `sky_panorama.py --below inpaint`.

  python merge_inpaint.py <pano_out_dir> <inpainted.png> [-o sky_pano_inpainted.jpg] [--feather 4]

<inpainted.png> is the filled inpaint_strip.png (any size, it is scaled back) or a filled
inpaint_input.png (2:1). Only masked pixels are taken from it, so whatever else the model changed
(colours often shift a little) is ignored. The strip carries `wrap` extra columns from the opposite
end on each side, so the model sees the sky continue across the 360-degree join; those duplicates
are cross-faded back into one.
"""
import argparse
import json
import os

import cv2
from sky_seams import imread, imwrite  # noqa: E402  (Korean paths)
import numpy as np


def merge(full, mask, result, job, feather, horizon_soft=3, forest=0, forest_max=10):
    H, W = full.shape[:2]
    r0, r1 = job['strip_rows']; p = job['wrap']
    if abs(result.shape[1] / result.shape[0] - 2) < 0.01:  # the whole panorama
        canvas = cv2.resize(result, (W, H), interpolation=cv2.INTER_CUBIC)
    else:  # the strip, W + 2p wide
        res = cv2.resize(result, (W + 2 * p, r1 - r0), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        mid = res[:, p:p + W].copy()
        ramp = np.linspace(0, 1, p)[None, :, None]  # 0 at the outer edge of the duplicate
        mid[:, :p] = mid[:, :p] * (1 - ramp[:, ::-1] * 0.5) + res[:, W + p:] * ramp[:, ::-1] * 0.5
        mid[:, -p:] = mid[:, -p:] * (1 - ramp * 0.5) + res[:, :p] * ramp * 0.5
        canvas = full.astype(np.float32).copy(); canvas[r0:r1] = mid
    a = mask.astype(np.float32) / 255
    if feather > 0:  # soften only outward, into the seen sky (the mask already reaches a little into it)
        k = int(feather * 3) * 2 + 1
        pad = np.concatenate([a[:, -k:], a, a[:, :k]], 1)
        a = np.maximum(a, cv2.GaussianBlur(pad, (k, k), feather)[:, k:-k])
    out = full.astype(np.float32) * (1 - a[..., None]) + canvas * a[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if forest > 0 and job.get('edge_row') is not None:  # the band takes the ground colour: no line to soften
        from sky_seams import distant_forest
        out = distant_forest(out, mask, job['edge_row'], height=forest, max_deg=forest_max)
    elif horizon_soft > 0 and job.get('edge_row') is not None:  # the filled sky meets the ground in a hard line
        from sky_seams import soften_horizon
        out = soften_horizon(out, job['edge_row'], int(round(horizon_soft / 180 * H)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('result')
    ap.add_argument('-o', '--out', default='sky_pano_inpainted.jpg')
    ap.add_argument('--feather', type=float, default=4)
    ap.add_argument('--horizon-soft', type=float, default=3,
                    help='blend the sky/ground line over about this many degrees. 0 = hard line. default 3')
    ap.add_argument('--forest', type=float, default=0,
                    help='paint a low hazy band of distant forest on the horizon, this fraction of the real tree '
                         'line height (1-5 deg). Darker behind half-transparent scene edges, no tree shapes. '
                         '0 = off (sky to the horizon). 0022 in SuperSplat: 0.2 too low, 0.6 stood out least (with the soft top and smooth ground of 2026-10-07)')
    ap.add_argument('--forest-max', type=float, default=10, help='highest the band may reach, degrees. default 10')
    a = ap.parse_args()
    job = json.load(open(os.path.join(a.dir, 'inpaint_job.json')))
    full = imread(os.path.join(a.dir, 'inpaint_input.png'), cv2.IMREAD_COLOR)
    mask = imread(os.path.join(a.dir, 'inpaint_mask.png'), cv2.IMREAD_GRAYSCALE)
    result = imread(a.result, cv2.IMREAD_COLOR)
    out = merge(full, mask, result, job, a.feather, a.horizon_soft, a.forest, a.forest_max)
    path = a.out if os.path.isabs(a.out) else os.path.join(a.dir, a.out)
    imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'-> {path}')


if __name__ == '__main__':
    main()
