"""Drop COLMAP points that sit in the sky, so training does not start with sky splats.

Clouds get matched during SfM and end up as points at arbitrary depths. With the sky masked out
("ignore") those starting splats never get a signal to go away. This keeps a point only if most of
its observations land outside the sky.

  python filter_sky_points.py <dataset> -o <out_sparse_dir>      # writes cameras/images/points3D.bin

Sky = black in masks/<image>.png AND bright AND not warm-coloured (so the masked-out person and
selfie stick, also black in the mask, do not count as sky).
"""
import argparse
import os
import shutil
import struct

import cv2
from sky_seams import imread, imwrite  # noqa: E402  (Korean paths)
import numpy as np


def read_images_obs(path):
    """image_id -> (name, xys[N,2])"""
    b = open(path, 'rb').read()
    n, = struct.unpack('<Q', b[:8]); o = 8; out = {}
    for _ in range(n):
        iid, = struct.unpack('<i', b[o:o + 4]); o += 64
        e = b.index(b'\0', o); name = b[o:e].decode(); o = e + 1
        npts, = struct.unpack('<Q', b[o:o + 8]); o += 8
        rec = np.frombuffer(b, dtype=[('x', '<f8'), ('y', '<f8'), ('id', '<i8')], count=npts, offset=o); o += npts * 24
        out[iid] = (name, np.stack([rec['x'], rec['y']], 1))
    return out


def read_points(path):
    """Yields (raw record bytes, [(image_id, point2D_idx), ...]) per point."""
    b = open(path, 'rb').read()
    n, = struct.unpack('<Q', b[:8]); o = 8; pts = []
    for _ in range(n):
        start = o
        o += 8 + 24 + 3 + 8  # id, xyz, rgb, error
        tl, = struct.unpack('<Q', b[o:o + 8]); o += 8
        track = np.frombuffer(b, dtype=[('img', '<i4'), ('idx', '<i4')], count=tl, offset=o); o += tl * 8
        pts.append((b[start:o], track))
    return pts


def sky_mask(img, mask):
    f = img.astype(np.float32) / 255
    return (mask < 128) & (f.max(2) > 0.4) & (f[..., 0] >= f[..., 2] * 0.95)


def shares(dataset, model='sparse/0', sky_masks=None, skip=()):
    """(raw point records, ids int64, share float32): per point the share of its observations that are sky
    (0 for a point with none). Also used by the batch tool's point editor to preview another --max-sky.
    *skip*: image names whose observations do not count at all (test views)."""
    model = os.path.join(dataset, model)
    imgs = read_images_obs(os.path.join(model, 'images.bin'))
    imgs = {i: v for i, v in imgs.items() if v[0].replace('\\', '/') not in skip}
    pts = read_points(os.path.join(model, 'points3D.bin'))

    # sky flag per (image, keypoint): load each image + mask once
    sky_kp = {}
    for k, (iid, (name, xy)) in enumerate(imgs.items()):
        if sky_masks:
            sm = imread(os.path.join(sky_masks, name + '.png'), cv2.IMREAD_GRAYSCALE)
            if sm is None:
                sky_kp[iid] = np.zeros(len(xy), bool); continue
            sky = sm > 127
        else:
            img = imread(os.path.join(dataset, 'images', name))
            m = imread(os.path.join(dataset, 'masks', name + '.png'), cv2.IMREAD_GRAYSCALE)
            if img is None or m is None:
                sky_kp[iid] = np.zeros(len(xy), bool); continue
            sky = sky_mask(img, m)
        px = np.clip(np.round(xy).astype(int), 0, [sky.shape[1] - 1, sky.shape[0] - 1])
        sky_kp[iid] = sky[px[:, 1], px[:, 0]]
        if (k + 1) % 40 == 0:
            print(f'  masks {k + 1}/{len(imgs)}', flush=True)

    share = np.zeros(len(pts), np.float32)
    for n, (raw, track) in enumerate(pts):
        flags = [sky_kp[i][j] for i, j in zip(track['img'], track['idx']) if i in sky_kp and j < len(sky_kp[i])]
        if flags:
            share[n] = np.mean(flags)
    ids = np.array([struct.unpack('<q', raw[:8])[0] for raw, _ in pts], np.int64)
    return [raw for raw, _ in pts], ids, share


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('-o', '--out', required=True, help='output sparse model folder')
    ap.add_argument('--model', default='sparse/0')
    ap.add_argument('--sky-masks', default=None,
                    help='folder of sky masks (white = sky, <image>.png) to use instead of guessing sky from masks/ + colour')
    ap.add_argument('--max-sky', type=float, default=0.5, help='drop a point if more than this share of its observations are sky. default 0.5')
    ap.add_argument('--report', default=None, help='also write ids and sky shares here (.npz), to cut again at another --max-sky')
    ap.add_argument('--skip-images', default='',
                    help='text file of images whose observations do not count (test views), one name a line')
    a = ap.parse_args()
    model = os.path.join(a.dataset, a.model)
    from sky_panorama import read_skip
    raws, ids, share = shares(a.dataset, a.model, a.sky_masks, read_skip(a.skip_images))
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        np.savez(a.report, ids=ids, share=share)
    pts = raws
    keep = [raw for raw, s in zip(raws, share) if s <= a.max_sky]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'points3D.bin'), 'wb') as f:
        f.write(struct.pack('<Q', len(keep)))
        for raw in keep:
            f.write(raw)
    for fn in ('cameras.bin', 'images.bin'):
        shutil.copy2(os.path.join(model, fn), os.path.join(a.out, fn))
    print(f'points: {len(pts):,} -> {len(keep):,} kept ({len(pts) - len(keep):,} sky points dropped) -> {a.out}')


if __name__ == '__main__':
    main()
