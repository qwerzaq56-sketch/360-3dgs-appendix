"""Build a sky panorama straight from the photos instead of training splats for it.

The sky is effectively at infinity, so where a sky pixel lands depends only on the camera's
rotation. Every frame's sky pixels are projected into one equirectangular panorama using the
COLMAP poses.

  python sky_panorama.py <dataset> -o out_dir                       # recommended settings (presets/recommended.json)
  python sky_panorama.py <dataset> -o out_dir --config fast_4k      # another preset, or your own JSON
  python sky_panorama_gui.py                                        # the same in a window, every setting explained

Dome splats: make them in SplatDesk from this output folder (File > Make sky dome, or
  splatdesk dome <out_dir> --dataset <dataset>                    # -> sky_dome.ply, same as the old --ply
  splatdesk merge scene.ply <out_dir>/sky_dome.ply -o out.ply     # the old --merge
). The old --ply / --merge dome output was removed on 2026-10-10 (dome generation lives only in
SplatDesk, matched in v0.3.51); ply keys in an older settings.json are ignored.

<dataset> needs sparse/0/{cameras,images}.bin, images/ and masks/ (spirula layout: black in the
mask = removed, i.e. sky and anything else masked out). --images, --masks and --model take other
folders (absolute, or relative to <dataset>); with all three absolute <dataset> can be left out.
Masks are <image name>.png (or the name with .png in place of its extension); --sky-white reads
masks where white = sky (sky_masks, or 1_prepare/masks/sky_masks).

Settings live in JSON, not in this file: without --config, presets/recommended.json is loaded (the
settings the studies settled on; edit it when they change). --config <file.json or preset name> loads
another one instead, --config none uses the plain defaults below. A preset may name a "base" preset
it changes. Flags on the command line win over all of it. Every run writes the settings it used to
<out>/settings.json, which works as a --config.

The code defaults are the plain behaviour (--below trees, no LaMa, no forest band, no webp).
--below inpaint runs LaMa (inpaint_lama.py) and the forest band right away; without the IOPaint venv
it warns and leaves the haze placeholder. --below inpaint-job stops at the job files for another tool.
"""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import struct
import sys

import cv2
from sky_seams import imread, imwrite  # noqa: E402  (Korean paths)
import numpy as np

import sky_seams as ss

CAM_MODELS = {0: ('SIMPLE_PINHOLE', 3), 1: ('PINHOLE', 4), 2: ('SIMPLE_RADIAL', 4), 3: ('RADIAL', 5),
              4: ('OPENCV', 8), 5: ('OPENCV_FISHEYE', 8), 6: ('FULL_OPENCV', 12), 7: ('FOV', 5),
              8: ('SIMPLE_RADIAL_FISHEYE', 4), 9: ('RADIAL_FISHEYE', 5), 10: ('THIN_PRISM_FISHEYE', 12),
              17: ('EQUIRECTANGULAR', 2)}  # params = width, height (Spirula / COLMAP 360)


PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'presets')
NOT_SETTINGS = ('dataset', 'out', 'config', 'images', 'masks', 'model', 'skip_images', 'frame_src')  # per run, not part of a setting
REMOVED = ('ply', 'ply_width', 'radius', 'merge')  # dome output, removed 2026-10-10 (SplatDesk makes domes)


def load_config(path, depth=0):
    """Option values from a JSON file or presets/<name>.json, after those of its "base" preset if any."""
    if not os.path.exists(path):
        if not os.path.exists(os.path.join(PRESETS, path + '.json')):
            sys.exit(f'config "{path}" not found (nor presets/{path}.json)')
        path = os.path.join(PRESETS, path + '.json')
    cfg = json.load(open(path, encoding='utf-8'))
    base = cfg.pop('base', None)
    if base and depth < 5:
        cfg = {**load_config(base, depth + 1)[0], **cfg}
    return cfg, path


def apply_config(ap, path):
    """Make the values in a JSON file (or presets/<name>.json) the parser's defaults."""
    cfg, path = load_config(path)
    known = {act.dest for act in ap._actions}
    vals = {}
    for k, v in cfg.items():
        if k.startswith('_'):  # comments
            continue
        d = k.lstrip('-').replace('-', '_')
        if d in REMOVED:  # an older settings.json
            continue
        if d not in known:
            sys.exit(f'{path}: unknown option "{k}"')
        if d not in NOT_SETTINGS:
            vals[d] = v
    ap.set_defaults(**vals)
    print(f'config {path}: {", ".join(f"{k}={v}" for k, v in vals.items())}', flush=True)


def write_settings(ap, a):
    """<out>/settings.json: every option this run used, usable again as --config."""
    s = {k: v for k, v in vars(a).items() if k not in NOT_SETTINGS}
    s = {'_dataset': a.dataset, '_images': a.images, '_masks': a.masks, '_model': a.model_dir,
         '_config': a.config, '_skip_images': a.skip_images, **s}
    with open(os.path.join(a.out, 'settings.json'), 'w', encoding='utf-8') as f:
        json.dump(s, f, indent=1, ensure_ascii=False)


def resolve_folders(a):
    """a.images, a.masks, a.model_dir: absolute folders (relative ones are under <dataset>); a.frame_src
    is what the worker contexts need to read a frame (see load_frame)."""
    def under(p, default):
        p = p or default
        if os.path.isabs(p):
            return p
        if not a.dataset:
            sys.exit(f'"{p}" is relative: give <dataset>, or absolute --images, --masks and --model')
        return os.path.join(a.dataset, p)
    a.images, a.masks = under(a.images, 'images'), under(a.masks, 'masks')
    a.model_dir = under(a.model, 'sparse/0')
    for what, p in (('images', a.images), ('masks', a.masks), ('model', a.model_dir)):
        if not os.path.isdir(p):
            sys.exit(f'{what} folder not found: {p}')
    a.frame_src = dict(images=a.images, masks=a.masks, sky_white=a.sky_white, skip=read_skip(a.skip_images))


def read_skip(path):
    """--skip-images: image names as the model has them (cam0/00155.jpg), one a line, # comments; set()."""
    if not path:
        return set()
    with open(path, encoding='utf-8-sig') as f:
        return {s.replace('\\', '/') for s in (x.split('#', 1)[0].strip() for x in f) if s}


def load_frame(c, name):
    """(colour image, mask with black = sky/removed) of one frame, either None when missing. The mask is
    <name>.png, or <name without extension>.png; white = sky masks (--sky-white) are inverted here.
    A --skip-images frame is missing: its pose still counts (world up), its pixels never."""
    if name.replace('\\', '/') in c.get('skip', ()):
        return None, None
    img = imread(os.path.join(c['images'], name), cv2.IMREAD_COLOR)
    mask = None
    for m in (name + '.png', os.path.splitext(name)[0] + '.png'):
        p = os.path.join(c['masks'], m)
        if os.path.exists(p):
            mask = imread(p, cv2.IMREAD_GRAYSCALE)
            break
    if mask is not None and c.get('sky_white'):
        mask = 255 - mask
    return img, mask


def read_cameras(path):
    b = open(path, 'rb').read()
    n, = struct.unpack('<Q', b[:8]); o = 8; cams = {}
    for _ in range(n):
        cid, mid, w, h = struct.unpack('<iiQQ', b[o:o + 24]); o += 24
        name, k = CAM_MODELS[mid]
        cams[cid] = (name, w, h, np.array(struct.unpack('<%dd' % k, b[o:o + 8 * k]))); o += 8 * k
    return cams


def read_images(path):
    b = open(path, 'rb').read()
    n, = struct.unpack('<Q', b[:8]); o = 8; imgs = []
    for _ in range(n):
        q = np.array(struct.unpack('<4d', b[o + 4:o + 36])); t = np.array(struct.unpack('<3d', b[o + 36:o + 60]))
        cid, = struct.unpack('<i', b[o + 60:o + 64]); o += 64
        e = b.index(b'\0', o); name = b[o:e].decode(); o = e + 1
        npts, = struct.unpack('<Q', b[o:o + 8]); o += 8 + npts * 24
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        imgs.append((name, cid, R, t))
    return imgs


def project(cam, d):
    """Camera-frame unit directions (N,3) -> pixel coords (N,2) and angle from the optical axis."""
    name, w, h, p = cam
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    theta = np.arccos(np.clip(z, -1, 1))
    if name == 'EQUIRECTANGULAR':  # sees all round: no optical-axis falloff (theta 0 = full weight)
        u = (np.arctan2(x, z) / (2 * np.pi) + 0.5) * w
        v = (0.5 - np.arcsin(np.clip(-y, -1, 1)) / np.pi) * h
        return np.stack([u, v], 1), np.zeros_like(theta)
    if 'FISHEYE' in name:
        r = np.maximum(np.hypot(x, y), 1e-12)
        u, v = theta * x / r, theta * y / r
        if name == 'THIN_PRISM_FISHEYE':
            fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sx2 = p
            r2 = u * u + v * v
            rad = k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3 + k4 * r2 ** 4
            du = u * rad + 2 * p1 * u * v + p2 * (r2 + 2 * u * u) + sx1 * r2
            dv = v * rad + 2 * p2 * u * v + p1 * (r2 + 2 * v * v) + sx2 * r2
            u, v = u + du, v + dv
        elif name == 'OPENCV_FISHEYE':
            fx, fy, cx, cy, k1, k2, k3, k4 = p
            t2 = theta * theta
            s = 1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4
            u, v = u * s, v * s
        else:
            sys.exit(f'camera model {name} not supported')
    else:
        zz = np.maximum(z, 1e-6)
        u, v = x / zz, y / zz
        if name == 'SIMPLE_PINHOLE':
            fx = fy = p[0]; cx, cy = p[1], p[2]
        elif name == 'PINHOLE':
            fx, fy, cx, cy = p
        elif name == 'OPENCV':
            fx, fy, cx, cy, k1, k2, p1, p2 = p
            r2 = u * u + v * v; rad = k1 * r2 + k2 * r2 * r2
            u, v = u * (1 + rad) + 2 * p1 * u * v + p2 * (r2 + 2 * u * u), v * (1 + rad) + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
        else:
            sys.exit(f'camera model {name} not supported')
    return np.stack([fx * u + cx, fy * v + cy], 1), theta


def sky_mask(img, mask, erode):
    """Sky = masked out (black), not warm-coloured (skin, wood) and not dark (hair, shadow)."""
    sky = mask < 128
    f = img.astype(np.float32) / 255
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    sky &= (f.max(2) > 0.4) & (b >= r * 0.95)
    sky = sky.astype(np.uint8)
    if erode > 0:  # keep away from tree edges, where leaves and sky mix
        sky = cv2.erode(sky, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
    return sky


def wrap_blur(img, sigma):
    """Gaussian blur that wraps around in longitude (columns), clamps at the top and bottom rows."""
    k = int(sigma * 3) * 2 + 1
    padded = np.concatenate([img[:, -k:], img, img[:, :k]], 1)
    return cv2.GaussianBlur(padded, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)[:, k:-k]


def masked_blur(img, mask, sigma):
    """Blur only the pixels where mask = 1, so the empty area doesn't bleed black into the edges."""
    num = wrap_blur(img * mask[..., None], sigma)
    den = wrap_blur(mask, sigma)
    return num / np.maximum(den, 1e-6)[..., None]


def clean_specks(band, have, thresh, W):
    """Fill leaves and twigs the masks let through. They are small and dark in the blue channel, where
    blue sky and white cloud are both bright, so a black-hat (closing minus image) on blue finds them
    without catching the blue gaps between clouds. They are filled from the sky around them."""
    k = 2 * max(1, W // 800) + 1
    blue = band[..., 0]
    hat = cv2.morphologyEx(blue, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    speck = (have & (hat > thresh)).astype(np.uint8)
    d = 2 * max(1, W // 3200) + 1
    speck = (cv2.dilate(speck, np.ones((d, d), np.uint8)) > 0) & have  # include their soft edges
    keep = (have & ~speck).astype(np.float32)
    fill = masked_blur(band.astype(np.float32), keep, W / 1400)
    out = band.copy(); out[speck] = np.clip(fill[speck], 0, 255).astype(np.uint8)
    return out, int(speck.sum())


_ctx = None


def _init_worker(ctx):
    global _ctx
    _ctx = ctx
    cv2.setNumThreads(1)  # parallelism comes from the worker processes


@contextlib.contextmanager
def _pool(workers, ctx):
    """mp.Pool that ends with close + join: `with mp.Pool()` ends in terminate(), and on some PCs (antivirus)
    TerminateProcess on a worker that is already exiting is denied, WinError 5 (10-26)."""
    pool = mp.Pool(workers, initializer=_init_worker, initargs=(ctx,))
    try:
        yield pool
    except BaseException:
        pool.terminate()
        raise
    pool.close()
    pool.join()


def _warp_small(chunk):
    return ss.warp_frames(_ctx, chunk, keep_frames=_ctx['keep_frames'])


def _detail(chunk):
    """Fine detail at full width, but only where the seam labels name each frame (plus room for the blur
    and the feather): every frame is projected for its own piece instead of its whole sky area."""
    c = _ctx; W, nb = c['W'], c['nb']
    labels = c['labels']; nbs, Ws = labels.shape
    pad = int(3 * c['sigma_d'] + 3 * c['feather']) + 2
    out = []
    for k, (name, cid, R, t) in chunk:
        reg = ss.label_region(labels, k, W, nb, pad)
        if reg is None:
            continue
        img, mask = load_frame(c, name)
        if img is None or mask is None:
            continue
        sky = sky_mask(img, mask, c['erode'])
        rows, cols = reg
        dc = band_dirs(c, rows, cols).reshape(-1, 3) @ R.T.astype(np.float32)
        sel = np.nonzero(dc[:, 2] > c['cos_max'])[0]
        uv, theta = project(c['cams'][cid], dc[sel].astype(np.float64))
        n = len(sel); padn = (-n) % 4096
        mx = np.pad(uv[:, 0], (0, padn), constant_values=-1).astype(np.float32).reshape(-1, 4096)
        my = np.pad(uv[:, 1], (0, padn), constant_values=-1).astype(np.float32).reshape(-1, 4096)
        col = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 3)[:n]
        ok = cv2.remap(sky * 255, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).reshape(-1)[:n] > 0
        shape = (len(rows), len(cols))
        frame = np.zeros((shape[0] * shape[1], 3), np.float32); m = np.zeros(shape[0] * shape[1], np.float32)
        loc = sel[ok]; frame[loc] = col[ok]; m[loc] = 1
        frame = frame.reshape(*shape, 3); m = m.reshape(shape)
        rs = np.minimum(rows * nbs // nb, nbs - 1); cs = np.minimum(cols * Ws // W, Ws - 1)
        w = (labels[np.ix_(rs, cs)] == k).astype(np.float32)
        if c['feather'] > 0:
            w = cv2.GaussianBlur(w, (0, 0), c['feather'])
        w *= m
        if not w.any():
            continue
        d = (frame - masked_blur(frame, m, c['sigma_d'])) * w[..., None]
        out.append((int(rows[0]), int(rows[-1]) + 1, cols, d.astype(np.float16), w.astype(np.float16)))
    return out


def band_dirs(c, rows, cols):
    """World directions of panorama pixels (rows within the band, columns) -> (len(rows), len(cols), 3)."""
    lat = (0.5 - (c['row0'] + rows + 0.5) / c['H']) * np.pi
    lon = ((cols + 0.5) / c['W'] - 0.5) * 2 * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    return (np.cos(LAT)[..., None] * (np.cos(LON)[..., None] * c['fwd'] + np.sin(LON)[..., None] * c['right'])
            + np.sin(LAT)[..., None] * c['up']).astype(np.float32)


def footprint(c, cam, R, sky, step=16):
    """Rows and columns of the panorama where this frame sees sky, found on a coarse grid first."""
    W, nb = c['W'], c['nb']
    rows = np.arange(0, nb, step); cols = np.arange(0, W, step)
    dc = band_dirs(c, rows, cols).reshape(-1, 3) @ R.T.astype(np.float32)
    hit = dc[:, 2] > c['cos_max']
    uv, _ = project(cam, dc[hit].astype(np.float64))
    u = np.round(uv[:, 0]).astype(int); v = np.round(uv[:, 1]).astype(int)
    inside = (u >= 0) & (v >= 0) & (u < sky.shape[1]) & (v < sky.shape[0])
    good = np.zeros(len(dc), bool); good[np.nonzero(hit)[0][inside]] = sky[v[inside], u[inside]] > 0
    good = cv2.dilate(good.reshape(len(rows), len(cols)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if not good.any():
        return None
    ri = np.nonzero(good.any(1))[0]
    r0 = max(0, (ri[0] - 1) * step); r1 = min(nb, (ri[-1] + 2) * step)
    ci = np.nonzero(good.any(0))[0]
    # smallest arc of columns covering everything: start right after the widest empty gap (it wraps around)
    gaps = np.diff(np.concatenate([ci, [ci[0] + len(cols)]]))
    k = int(np.argmax(gaps))
    if gaps[k] <= 3:
        return np.arange(r0, r1), np.arange(W)
    start = ci[(k + 1) % len(ci)] - 1; end = ci[k] + 2  # in coarse columns, may wrap
    n = (end - start) % len(cols) or len(cols)
    return np.arange(r0, r1), (start * step + np.arange(n * step)) % W


class Best:
    """Per pixel, the fine detail of the frame that faces it most directly. Only one frame: averaging
    neighbouring video frames (which all face about the same way) blurs the moving clouds."""

    def __init__(self, nb, W):
        self.s = np.zeros((nb, W), np.float32); self.d = np.zeros((nb, W, 3), np.float16)

    def add(self, at, s, d):
        win = s > self.s[at]
        self.s[at] = np.where(win, s, self.s[at]); self.d[at] = np.where(win[..., None], d, self.d[at])

    def merge(self, o):
        self.add((slice(None), slice(None)), o.s, o.d)


def _accumulate(chunk):
    """Project a list of frames; returns this worker's sums over the whole band."""
    c = _ctx; W, nb = c['W'], c['nb']
    acc = np.zeros((nb, W, 3), np.float32); wsum = np.zeros((nb, W), np.float32)
    top = Best(nb, W) if c['twoband'] else None
    labels = c.get('labels')
    if labels is not None:  # detail from the frame the seam labels name, feathered across the seam
        ldet = np.zeros((nb, W, 3), np.float32); lw = np.zeros((nb, W), np.float32)
        nbs, Ws = labels.shape
    for k, (name, cid, R, t) in chunk:
        img, mask = load_frame(c, name)
        if img is None or mask is None:
            print(f'  skip {name} (image or mask missing)', flush=True); continue
        sky = sky_mask(img, mask, c['erode'])
        fp = footprint(c, c['cams'][cid], R, sky)
        if fp is None:
            continue
        rows, cols = fp
        dc = band_dirs(c, rows, cols).reshape(-1, 3) @ R.T.astype(np.float32)  # world -> camera
        sel = np.nonzero(dc[:, 2] > c['cos_max'])[0]
        uv, theta = project(c['cams'][cid], dc[sel].astype(np.float64))
        # remap wants 2D maps under 32767 per side: lay the samples out in rows of 4096
        n = len(sel); pad = (-n) % 4096
        mx = np.pad(uv[:, 0], (0, pad), constant_values=-1).astype(np.float32).reshape(-1, 4096)
        my = np.pad(uv[:, 1], (0, pad), constant_values=-1).astype(np.float32).reshape(-1, 4096)
        col = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 3)[:n]
        ok = cv2.remap(sky * 255, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).reshape(-1)[:n] > 0
        shape = (len(rows), len(cols))
        frame = np.zeros((shape[0] * shape[1], 3), np.float32); m = np.zeros(shape[0] * shape[1], np.float32)
        cosw = np.zeros(shape[0] * shape[1], np.float32)
        loc = sel[ok]; frame[loc] = col[ok]; m[loc] = 1; cosw[loc] = np.cos(theta[ok])
        frame = frame.reshape(*shape, 3); m = m.reshape(shape); cosw = cosw.reshape(shape)
        low = masked_blur(frame, m, c['sigma_d']) if c['twoband'] else None
        r0, r1 = rows[0], rows[-1] + 1
        w = m * cosw ** c['power']
        acc[r0:r1, cols] += frame * w[..., None]; wsum[r0:r1, cols] += w
        if c['twoband']:
            top.add((slice(r0, r1), cols), m * cosw, frame - low)
        if labels is not None:
            rs = np.minimum(rows * nbs // nb, nbs - 1); cs = np.minimum(cols * Ws // W, Ws - 1)
            sel = (labels[np.ix_(rs, cs)] == k).astype(np.float32)
            if sel.any():
                if c['feather'] > 0:
                    sel = cv2.GaussianBlur(sel, (0, 0), c['feather'])
                sel *= m
                ldet[r0:r1, cols] += (frame - low) * sel[..., None]; lw[r0:r1, cols] += sel
        print(f'  {name}: {shape[0]}x{shape[1]} px', flush=True)
    if labels is not None:
        return acc, wsum, top, ldet, lw
    return acc, wsum, top, None, None


def build_parser():
    """The command line options (sky_panorama_gui.py reads their defaults and choices from here)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', nargs='?', default='',
                    help='folder with images/, masks/ and sparse/0 (optional when --images, --masks and --model are absolute)')
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--model', default='sparse/0', help='COLMAP model folder (cameras.bin, images.bin). default sparse/0')
    ap.add_argument('--images', default='', help='photo folder. default <dataset>/images')
    ap.add_argument('--masks', default='', help='mask folder (<image name>.png). default <dataset>/masks')
    ap.add_argument('--skip-images', default='',
                    help='text file of images to leave out (test views), one name a line as in the model')
    ap.add_argument('--sky-white', action='store_true',
                    help='masks are white = sky (default: black = sky, i.e. black = removed)')
    ap.add_argument('--width', type=int, default=8192, help='panorama width (height = width/2). default 8192')
    ap.add_argument('--min-elev', type=float, default=-5, help='lowest elevation to fill, degrees. default -5')
    ap.add_argument('--max-theta', type=float, default=90, help='ignore pixels further than this from the optical axis. default 90')
    ap.add_argument('--erode', type=int, default=10, help='shrink each sky mask by this many pixels. default 10')
    ap.add_argument('--power', type=float, default=4,
                    help='weight = cos(angle from optical axis)^power. Higher favours the single sharpest view '
                         '(less blur from moving clouds, more visible seams). default 4')
    ap.add_argument('--blend', choices=['twoband', 'mean'], default='twoband',
                    help='twoband: average only the coarse colour across frames and take fine detail from the best-facing '
                         'frames per pixel (sharp, seams hidden). mean: plain weighted average (blurry). default twoband')
    ap.add_argument('--detail-sigma', type=float, default=None,
                    help='twoband split scale in panorama pixels; detail finer than this comes from one frame. default width/512')
    ap.add_argument('--seams', choices=['cut', 'keys', 'best'], default='cut',
                    help='which frame gives the fine detail where. cut: a few key frames, hand-overs moved into flat '
                         'sky by a graph cut (no broken clouds). keys: key frames only. best: the most facing frame per '
                         'pixel (v4/v5 behaviour, clouds break at many seams). default cut')
    ap.add_argument('--seam-width', type=int, default=1024,
                    help='panorama width the seams are worked out at (they are scaled up). default 1024')
    ap.add_argument('--zenith', type=float, default=80,
                    help='one frame takes the whole sky above this elevation, so no seam crosses the pole '
                         '(where it shows as a hard-edged box). 0 = off. default 80')
    ap.add_argument('--key-tol', type=float, default=0.1,
                    help='key frames: how much less directly (cos) a key frame may face a pixel than the best one. default 0.1')
    ap.add_argument('--seam-feather', type=float, default=None,
                    help='blend width across a seam, panorama px. default width/2048')
    ap.add_argument('--below', choices=['trees', 'haze', 'inpaint', 'inpaint-job'], default='trees',
                    help='what fills the part never seen as sky. trees: the photos\' own tree and ground colour, '
                         'blurred, then darker ground under the band. haze: the lowest sky colour fading to one haze '
                         'colour (v4/v5 behaviour; shows as a light band under the scene in viewers). inpaint: sky '
                         'down to --horizon is filled by LaMa (inpaint_lama.py) plus the --forest band, ground below as trees. '
                         'inpaint-job: the same, but stop at the files for an inpainting tool (inpaint_mask.png, '
                         'a strip to fill; merge back with inpaint_lama.py or merge_inpaint.py). default trees')
    ap.add_argument('--tree-width', type=int, default=4096,
                    help='--below trees: panorama width the tree and ground colour is projected at. Lower makes the '
                         'tree line blocky. default 4096 (--below inpaint uses the --seam-width pass)')
    ap.add_argument('--horizon', type=float, default=0,
                    help='--below inpaint: elevation (deg) the AI-filled sky reaches down to. default 0')
    ap.add_argument('--inpaint-grow', type=float, default=8,
                    help='--below inpaint: grow the mask this many px up into the seen sky, so leaves and twigs along '
                         'the tree line are repainted too. Px at 8192 wide, scaled with --width. default 8; 48 covers '
                         'most leaves')
    ap.add_argument('--forest', type=float, default=0,
                    help='--below inpaint: distant forest band height as a fraction of the tree line (see '
                         'merge_inpaint.py). 0 = sky down to the horizon. default 0')
    ap.add_argument('--forest-max', type=float, default=10, help='--below inpaint: highest the band may reach, deg. default 10')
    ap.add_argument('--iopaint', default=None, help='--below inpaint: iopaint executable. default the tools venv, then PATH')
    ap.add_argument('--skybox', default='',
                    help='also write the panorama as a SuperSplat/PlayCanvas skybox (left-right mirrored webp) with '
                         'this file name, relative to -o. default "" = no')
    ap.add_argument('--inpaint-overlap', type=int, default=None,
                    help='--below inpaint: extend the mask this many px below the horizon so sky and ground blend. '
                         'default width/512')
    ap.add_argument('--speck', type=float, default=20,
                    help='after blending, fill small dark specks (leaves and twigs the masks let through) whose blue '
                         'channel is this much below their surroundings. 0 = off. default 20')
    ap.add_argument('--workers', type=int, default=6,
                    help='frames projected in parallel; each needs about 1.5 GB at width 8192. default 6')
    ap.add_argument('--frames', default=None, help='only use images whose name contains this text, e.g. cam0')
    ap.add_argument('--from-raw', action='store_true',
                    help='skip the projection and reuse <out>/sky_pano_raw.png from an earlier run (same --width, --min-elev)')
    ap.add_argument('--config', default='recommended',
                    help='JSON of option values (keys as the long option names, - or _), or a preset name from '
                         'presets/ (e.g. fast_4k). none = only the code defaults. Command-line flags win over it. '
                         'default recommended')
    return ap


def main():
    ap = build_parser()
    a = ap.parse_args()
    if a.config and a.config != 'none':
        apply_config(ap, a.config)
        a = ap.parse_args()
    resolve_folders(a)
    os.makedirs(a.out, exist_ok=True)
    write_settings(ap, a)

    cams = read_cameras(os.path.join(a.model_dir, 'cameras.bin'))
    if any(cam[0] == 'EQUIRECTANGULAR' for cam in cams.values()):
        a.max_theta = 181  # a 360 frame has no optical-axis edge: keep every direction
    imgs = read_images(os.path.join(a.model_dir, 'images.bin'))
    if a.frames:
        imgs = [im for im in imgs if a.frames in im[0]]
    ups = np.array([R.T @ np.array([0, -1.0, 0]) for _, _, R, _ in imgs])
    up = ups.mean(0); up /= np.linalg.norm(up)
    fwd = np.array([1.0, 0, 0]) - up * up[0]
    if np.linalg.norm(fwd) < 0.1:
        fwd = np.array([0, 1.0, 0]) - up * up[1]
    fwd /= np.linalg.norm(fwd); right = np.cross(up, fwd)
    print(f'{len(imgs)} images, world up {up.round(3)} (agreement {np.mean(ups @ up):.3f})')

    W = a.width; H = W // 2
    row0 = 0; row1 = int((90 - a.min_elev) / 180 * H)  # rows from zenith down to min elevation
    nb = row1 - row0
    twoband = a.blend == 'twoband' and not a.from_raw
    sigma_d = a.detail_sigma or W / 512
    work = list(enumerate(imgs))
    labels = tree_s = None
    need_labels = twoband and a.seams != 'best'
    inpaint = a.below in ('inpaint', 'inpaint-job')
    if need_labels or a.below == 'trees' or inpaint:
        Ws = min(a.seam_width, W); Hs = Ws // 2; nbs = int((90 - a.min_elev) / 180 * Hs)
        ctx_s = dict(**a.frame_src, cams=cams, W=Ws, H=Hs, row0=0, nb=nbs, fwd=fwd, right=right, up=up,
                     cos_max=np.cos(np.radians(a.max_theta)), erode=max(1, a.erode * Ws // W), keep_frames=need_labels)
        workers = max(1, min(a.workers, len(imgs)))
        print(f'first pass at {Ws} wide (seams, tree colour)', flush=True)
        frames = []; tree_s = np.zeros((nbs, Ws, 3), np.float32); tw_s = np.zeros((nbs, Ws), np.float32)
        sacc = np.zeros((nbs, Ws, 3), np.float32); sw = np.zeros((nbs, Ws), np.float32)
        with _pool(workers, ctx_s) as pool:
            for out, t_, w_, sa_, sw_ in pool.imap_unordered(_warp_small, [work[i::workers] for i in range(workers)]):
                frames += out; tree_s += t_; tw_s += w_; sacc += sa_; sw += sw_
        sky_c = (sacc, sw)  # coarse sky colour: blurred by sigma_d (16 px at 8K = 2 px here) anyway
        Wt = min(a.tree_width, W)
        if a.below == 'trees' and Wt != Ws:  # the tree line is in view there: tree colour at a higher width.
            # (--below inpaint only uses it under the horizon, where the first pass is plenty)
            Ht = Wt // 2; nbt = int((90 - a.min_elev) / 180 * Ht)
            ctx_t = dict(ctx_s, W=Wt, H=Ht, nb=nbt, erode=max(1, a.erode * Wt // W), keep_frames=False, tree_only=True)
            print(f'tree colour pass at {Wt} wide', flush=True)
            tree_s = np.zeros((nbt, Wt, 3), np.float32); tw_s = np.zeros((nbt, Wt), np.float32)
            with _pool(workers, ctx_t) as pool:
                for _, t_, w_, _, _ in pool.imap_unordered(_warp_small, [work[i::workers] for i in range(workers)]):
                    tree_s += t_; tw_s += w_
        if need_labels:
            frames.sort(key=lambda f: f['k'])
            lab = ss.frame_labels(frames, Ws, nbs, a.seams, a.key_tol, zenith=a.zenith, log=lambda m: print(m, flush=True))
            ids = np.array([f['k'] for f in frames])
            labels = np.where(lab >= 0, ids[np.maximum(lab, 0)], -1).astype(np.int32)
            imwrite(os.path.join(a.out, 'seam_labels.png'),
                        np.where(labels[..., None] >= 0, np.random.default_rng(1).integers(40, 255, (len(imgs), 3))
                                 .astype(np.uint8)[np.maximum(labels, 0)], 0))
        del frames
    fast = labels is not None and not a.from_raw
    if fast:
        # coarse colour: the cos^4-weighted mean from the tree pass, blurred there and scaled up (it is
        # blurred by sigma_d anyway). Fine detail: each frame only for its labelled piece, at full width.
        sacc, sw = sky_c; nbt, Wt = sw.shape
        have_c = sw > 0
        mean_c = np.where(have_c[..., None], sacc / np.maximum(sw, 1e-6)[..., None], 0).astype(np.float32)
        coarse_c = masked_blur(mean_c, have_c.astype(np.float32), sigma_d * Wt / W)
        coarse = cv2.resize(coarse_c, (W, nb), interpolation=cv2.INTER_CUBIC)
        ctx = dict(**a.frame_src, cams=cams, W=W, H=H, row0=row0, nb=nb, fwd=fwd, right=right, up=up,
                   cos_max=np.cos(np.radians(a.max_theta)), erode=a.erode, sigma_d=sigma_d, labels=labels,
                   feather=a.seam_feather or W / 2048)
        used = [w for w in work if (labels == w[0]).any()]
        workers = max(1, min(a.workers, len(used)))
        print(f'fine detail at {W} wide: {len(used)} labelled frames, {workers} worker processes', flush=True)
        ldet = np.zeros((nb, W, 3), np.float32); lw = np.zeros((nb, W), np.float32)
        with _pool(workers, ctx) as pool:
            for patches in pool.imap_unordered(_detail, [[w] for w in used]):
                for r0_, r1_, cols, d, w in patches:
                    ldet[r0_:r1_, cols] += d.astype(np.float32); lw[r0_:r1_, cols] += w.astype(np.float32)
        have = lw > 1e-3
        band = np.zeros((nb, W, 3), np.float32)
        band[have] = coarse[have] + ldet[have] / lw[have, None]
        # sky that other frames saw but the labelled one did not (its mask is a little tighter at full
        # width, mostly along the tree line): coarse colour only, rather than a hole
        k = 2 * int(np.ceil(W / Wt)) + 1  # one low-res pixel in from its edge, so no blocks spill onto trees
        fallback = (cv2.erode(cv2.resize(have_c.astype(np.uint8), (W, nb), interpolation=cv2.INTER_NEAREST),
                              np.ones((k, k), np.uint8)) > 0) & ~have
        band[fallback] = coarse[fallback]; have |= fallback
        print(f'coarse colour only on {np.mean(fallback):.2%} of the band', flush=True)
        band = np.clip(band, 0, 255).astype(np.uint8)
        print(f'sky covered {np.mean(have):.1%} of the band', flush=True)
        pano = np.zeros((H, W, 4), np.uint8)
        pano[row0:row1, :, :3] = band; pano[row0:row1, :, 3] = have * 255
        imwrite(os.path.join(a.out, 'sky_pano_raw.png'), pano)
    if not a.from_raw and not fast:
        ctx = dict(**a.frame_src, cams=cams, W=W, H=H, row0=row0, nb=nb, fwd=fwd, right=right, up=up,
                   cos_max=np.cos(np.radians(a.max_theta)), erode=a.erode, power=a.power,
                   twoband=twoband, sigma_d=sigma_d, labels=labels, feather=a.seam_feather or W / 2048)
        workers = max(1, min(a.workers, len(imgs)))
        chunks = [work[k::workers] for k in range(workers)]
        print(f'projecting with {workers} worker processes', flush=True)
        acc = wsum = top = ldet = lw = None
        with _pool(workers, ctx) as pool:
            for r in pool.imap_unordered(_accumulate, chunks):
                if acc is None:
                    acc, wsum, top, ldet, lw = r
                else:
                    acc += r[0]; wsum += r[1]
                    if twoband:
                        top.merge(r[2])
                    if ldet is not None:
                        ldet += r[3]; lw += r[4]
        acc = acc.reshape(-1, 3); wsum = wsum.reshape(-1)
        print(f'sky covered {np.mean(wsum > 0):.1%} of the band', flush=True)

    if fast:
        pass
    elif a.from_raw:
        pano = imread(os.path.join(a.out, 'sky_pano_raw.png'), cv2.IMREAD_UNCHANGED)
        if pano is None or pano.shape[:2] != (H, W):
            sys.exit('sky_pano_raw.png missing or a different size than --width')
        band = pano[row0:row1, :, :3].copy(); have = pano[row0:row1, :, 3] > 0
    else:
        have = wsum > 0
        mean = np.zeros((nb * W, 3), np.float32)
        mean[have] = acc[have] / wsum[have, None]
        if twoband:  # coarse colour from the average (no seams) + fine detail from the best frame (sharp)
            coarse = masked_blur(mean.reshape(nb, W, 3), have.reshape(nb, W).astype(np.float32), sigma_d).reshape(-1, 3)
            det = top.d.reshape(-1, 3).astype(np.float32)
            if ldet is not None:  # seam labels; the best frame only where the labelled frame had no sky
                ok = lw.reshape(-1) > 1e-3
                det[ok] = ldet.reshape(-1, 3)[ok] / lw.reshape(-1)[ok, None]
                print(f'detail from seam labels on {np.mean(ok[have]):.1%} of the sky', flush=True)
            mean[have] = coarse[have] + det[have]
        band = np.clip(mean, 0, 255).astype(np.uint8)
        band = band.reshape(row1 - row0, W, 3); have = have.reshape(row1 - row0, W)
        pano = np.zeros((H, W, 4), np.uint8)
        pano[row0:row1, :, :3] = band; pano[row0:row1, :, 3] = have * 255
        imwrite(os.path.join(a.out, 'sky_pano_raw.png'), pano)
    if a.speck > 0:
        band, n = clean_specks(band, have, a.speck, W)
        print(f'filled {n:,} speck pixels (leaves)', flush=True)
    tree_up = known_up = None
    if a.below == 'trees' or inpaint:
        tree_known = tw_s > 0
        tree_c = np.where(tree_known[..., None], tree_s / np.maximum(tw_s, 1e-6)[..., None], 0).astype(np.float32)
        tree_up = cv2.resize(tree_c, (W, nb), interpolation=cv2.INTER_LINEAR)
        known_up = cv2.resize(tree_known.astype(np.uint8), (W, nb), interpolation=cv2.INTER_NEAREST) > 0
    if a.below == 'trees':
        filled = np.clip(ss.fill_unseen(band, have, tree_up, known_up, W), 0, 255).astype(np.uint8)
        full = np.zeros((H, W, 3), np.uint8)
        full[row0:] = np.clip(ss.below_band(filled, H - row0), 0, 255).astype(np.uint8)
    elif a.below == 'haze':
        filled = ss.fill_haze(band, have, W)
        full = np.zeros((H, W, 3), np.uint8); full[row0:row1] = filled
        full[row1:] = filled[-1]  # extend the lowest row down to the bottom for a complete skybox
    else:  # inpaint: sky down to the horizon is left to an AI inpainting model, ground below as 'trees'
        hr = int(round((90 - a.horizon) / 180 * H)) - row0
        grow = max(1, round(a.inpaint_grow * W / 8192))
        filled, mask = ss.inpaint_prep(band, have, tree_up, known_up, W, hr, grow, a.inpaint_overlap)
        full = np.zeros((H, W, 3), np.uint8)
        full[row0:] = np.clip(ss.below_band(filled, H - row0), 0, 255).astype(np.uint8)
        mfull = np.zeros((H, W), np.uint8); mfull[row0:row0 + nb] = mask * 255
        overlap = a.inpaint_overlap if a.inpaint_overlap is not None else max(1, W // 512)
        ss.write_inpaint_job(a.out, full, mfull, log=lambda m: print(m, flush=True), edge_row=row0 + hr + overlap)
        if a.below == 'inpaint':
            from inpaint_lama import run_lama
            try:
                full = run_lama(a.out, iopaint=a.iopaint, forest=a.forest, forest_max=a.forest_max,
                                log=lambda m: print(m, flush=True))
                print(f'LaMa sky + forest band {a.forest} merged', flush=True)
            except (FileNotFoundError, OSError) as e:
                print(f'WARNING: LaMa skipped ({e}); sky_pano.jpg keeps the haze placeholder. '
                      f'Run inpaint_lama.py {a.out} after installing IOPaint.', flush=True)
    imwrite(os.path.join(a.out, 'sky_pano.jpg'), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'panorama {W}x{H}: {np.mean(have):.1%} of the band seen directly, rest inpainted -> {a.out}')
    if a.skybox:
        print('skybox -> ' + ss.write_skybox(full, a.skybox if os.path.isabs(a.skybox) else os.path.join(a.out, a.skybox)))


if __name__ == '__main__':
    main()
