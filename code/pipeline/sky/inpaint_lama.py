"""Fill the sky down to the horizon with LaMa (IOPaint), after `sky_panorama.py --below inpaint`.

  python inpaint_lama.py <pano_out_dir> [--scale 8] [--forest 0.6] [--iopaint .../iopaint.exe]

sky_panorama.py --below inpaint runs this itself; run it by hand to redo only this step (after --below
inpaint-job, or to try other values). Unset options come from <dir>/settings.json, i.e. the run that made
the job, so a re-run matches it.

What worked on 0022 (2026-10-06), and why:
  - The strip is cut at the bottom of the mask, so LaMa sees only sky. With the ground below it in view,
    LaMa blends sky into ground and paints a grey haze band instead of sky.
  - It runs at 1/8 size. At full size or 1/4 the mask is hundreds of px tall, more than LaMa handles: it
    fills with a grainy grey texture. At 1/8 it continues the clouds. Sky near the horizon has little
    fine detail, so the upscale costs little.
Writes sky_pano_inpainted.jpg (via merge_inpaint.py) and keeps the intermediate files in lama/.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile

import cv2
from sky_seams import imread, imwrite  # noqa: E402  (Korean paths)
import numpy as np

from merge_inpaint import merge

DEFAULT_IOPAINT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'iopaint-venv',
                                                'Scripts', 'iopaint.exe'))
# the shared package (make_package.py) keeps it beside the scripts: install_lama.bat makes it there
LOCAL_IOPAINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'iopaint-venv', 'Scripts', 'iopaint.exe')


def find_iopaint(path=None):
    """The iopaint executable: `path`, the tools venv, one beside these scripts, or one on PATH. None if there is none."""
    for p in (path, DEFAULT_IOPAINT, LOCAL_IOPAINT):
        if p and os.path.exists(p):
            return p
    return shutil.which('iopaint')


def run_lama(d, scale=8, iopaint=None, device='cpu', colour_match=1.0, colour_sigma=6, horizon_soft=3,
             forest=0.6, forest_max=10, log=print):
    """Fill the inpaint job in folder `d` with LaMa and merge it back. Returns the finished panorama (BGR uint8)."""
    exe = find_iopaint(iopaint)
    if exe is None:
        raise FileNotFoundError('iopaint not found (expected ' + DEFAULT_IOPAINT + ')')
    job = json.load(open(os.path.join(d, 'inpaint_job.json')))
    strip = imread(os.path.join(d, 'inpaint_strip.png'), cv2.IMREAD_COLOR)
    smask = imread(os.path.join(d, 'inpaint_strip_mask.png'), cv2.IMREAD_GRAYSCALE)
    cut = int(np.nonzero(smask.any(1))[0][-1]) + 1  # sky only: drop the ground rows under the mask
    work = os.path.join(d, 'lama'); img_d = os.path.join(work, 'in'); msk_d = os.path.join(work, 'mask')
    out_d = os.path.join(work, 'out')
    for p in (img_d, msk_d, out_d):
        os.makedirs(p, exist_ok=True)
    size = (strip.shape[1] // scale, cut // scale)
    imwrite(os.path.join(img_d, 'sky.png'), cv2.resize(strip[:cut], size, interpolation=cv2.INTER_AREA))
    imwrite(os.path.join(msk_d, 'sky.png'),
                (cv2.resize(smask[:cut], size, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255)
    log(f'LaMa on {size[0]}x{size[1]} (1/{scale} of the strip)')
    # iopaint runs on a copy in %TEMP%: on one PC a Korean job path reached it through iopaint.bat as a folder that
    # does not exist (10-26). shortcut: a Korean Windows user name puts %TEMP% under Korean too, then pick another root
    with tempfile.TemporaryDirectory(prefix='sb_lama_') as t:
        for s, src in (('in', img_d), ('mask', msk_d)):
            os.makedirs(os.path.join(t, s))
            shutil.copy(os.path.join(src, 'sky.png'), os.path.join(t, s, 'sky.png'))
        r = subprocess.run([exe, 'run', '--model=lama', f'--device={device}', f'--image={t}\\in',
                            f'--mask={t}\\mask', f'--output={t}\\out'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not os.path.isfile(os.path.join(t, 'out', 'sky.png')):
            # its output only when it fails: the progress bars would fill the log (10-26)
            tail = r.stdout.decode('utf-8', 'replace').strip().splitlines()[-25:]
            raise RuntimeError(f'LaMa (iopaint) failed, exit {r.returncode}:\n' + '\n'.join(tail))
        shutil.copy(os.path.join(t, 'out', 'sky.png'), os.path.join(out_d, 'sky.png'))
    filled = strip.copy()
    res = imread(os.path.join(out_d, 'sky.png'), cv2.IMREAD_COLOR).astype(np.float32)
    if colour_match > 0:  # keep LaMa's cloud texture, take the coarse colour of the placeholder (seen sky carried down)
        ph = imread(os.path.join(img_d, 'sky.png'), cv2.IMREAD_COLOR).astype(np.float32)
        m = imread(os.path.join(msk_d, 'sky.png'), cv2.IMREAD_GRAYSCALE)[..., None] > 0
        shift = cv2.GaussianBlur(ph, (0, 0), colour_sigma) - cv2.GaussianBlur(res, (0, 0), colour_sigma)
        res = np.where(m, res + colour_match * shift, res)
    res = np.clip(res, 0, 255).astype(np.uint8)
    filled[:cut] = cv2.resize(res, (strip.shape[1], cut), interpolation=cv2.INTER_CUBIC)
    imwrite(os.path.join(work, 'strip_filled.png'), filled)
    full = imread(os.path.join(d, 'inpaint_input.png'), cv2.IMREAD_COLOR)
    mask = imread(os.path.join(d, 'inpaint_mask.png'), cv2.IMREAD_GRAYSCALE)
    return merge(full, mask, filled, job, 4, horizon_soft, forest, forest_max)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--scale', type=int, default=8, help='run LaMa at 1/scale size. default 8')
    ap.add_argument('--iopaint', default=None, help=f'iopaint executable. default {DEFAULT_IOPAINT}, then PATH')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--colour-match', type=float, default=1.0,
                    help='replace the coarse colour of what LaMa made with the haze placeholder (the lowest seen sky '
                         'colour, carried down), keeping its cloud texture. 0 = LaMa as is. default 1')
    ap.add_argument('--colour-sigma', type=float, default=6, help='colour-match blur, px at 1/scale size. default 6')
    ap.add_argument('--horizon-soft', type=float, default=3, help='see merge_inpaint.py. default 3')
    ap.add_argument('--forest', type=float, default=None,
                    help='distant forest band, see merge_inpaint.py. 0 = off (sky to the horizon). default from '
                         'settings.json, else 0')
    ap.add_argument('--forest-max', type=float, default=None,
                    help='highest the band may reach, degrees. default from settings.json, else 10')
    ap.add_argument('--skybox', default=None,
                    help='also write a SuperSplat/PlayCanvas skybox (left-right mirrored webp) here. "" = no. '
                         'default from settings.json, else no')
    ap.add_argument('-o', '--out', default='sky_pano_inpainted.jpg')
    a = ap.parse_args()
    run = os.path.join(a.dir, 'settings.json')
    run = json.load(open(run, encoding='utf-8')) if os.path.exists(run) else {}
    for k, d in (('forest', 0), ('forest_max', 10), ('skybox', ''), ('iopaint', None)):
        if getattr(a, k) is None:
            setattr(a, k, run.get(k, d))
    out = run_lama(a.dir, a.scale, a.iopaint, a.device, a.colour_match, a.colour_sigma, a.horizon_soft,
                   a.forest, a.forest_max)
    path = a.out if os.path.isabs(a.out) else os.path.join(a.dir, a.out)
    imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'-> {path}')
    if a.skybox:
        from sky_seams import write_skybox
        print('-> ' + write_skybox(out, a.skybox if os.path.isabs(a.skybox) else os.path.join(a.dir, a.skybox)))


if __name__ == '__main__':
    main()
