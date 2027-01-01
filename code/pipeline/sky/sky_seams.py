"""Where one photo hands over to the next in the sky panorama, and what goes below the tree line.

Plain numpy/OpenCV, no paths baked in, so other scripts can share it.

Seams: the panorama's fine detail comes from one frame per pixel. Clouds move between frames, so
wherever that frame changes the clouds can break. `frame_labels` picks a few key frames that face
the sky well and lets a graph cut route the hand-overs through flat sky (OpenCV
GraphCutSeamFinder, COST_COLOR_GRAD). It runs on a small panorama (1024 wide by default); the
labels are frame indices, so they are simply scaled up to the final width.

Below the tree line: `project_frames` also averages what the masks kept (trees, ground) into the
panorama, so the never-seen-as-sky part can be filled with the photos' own dark tree colour
instead of a light haze.
"""
import os
import time

import cv2
import numpy as np


# cv2.imread / imwrite cannot open a path with Korean (non-ASCII) characters on Windows (10-26, 바탕화면\버추얼프로덕션)
def imread(path, flag=cv2.IMREAD_COLOR):
    if not os.path.isfile(path):
        return None
    return cv2.imdecode(np.fromfile(path, np.uint8), flag)


def imwrite(path, img, params=()):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or '.png', img, list(params))
    if ok:
        buf.tofile(path)
    return ok


def cols_of(f, W):
    return (f['start'] + np.arange(f['frame'].shape[1])) % W


def warp_frames(c, chunk, keep_frames=True):
    """Project frames into the band. Returns per-frame sky data (colour, mask, cos of the angle from
    the optical axis, in the frame's footprint) and the cos^4-weighted sum of the kept (tree) colour.
    `c` is the panorama context of sky_panorama.py (W, nb, cams, images, masks, erode, ...)."""
    import sky_panorama as sp
    W, nb = c['W'], c['nb']
    out = []
    tree = np.zeros((nb, W, 3), np.float32); tw = np.zeros((nb, W), np.float32)
    sacc = np.zeros((nb, W, 3), np.float32); sw = np.zeros((nb, W), np.float32)
    for k, (name, cid, R, t) in chunk:
        img, mask = sp.load_frame(c, name)
        if img is None or mask is None:
            continue
        sky = sp.sky_mask(img, mask, c['erode'])
        keep = (mask >= 128).astype(np.uint8)  # trees, ground, people: what the masks kept
        for kind, m_img in (('sky', sky), ('tree', keep)):
            if kind == 'sky' and c.get('tree_only'):
                continue
            fp = sp.footprint(c, c['cams'][cid], R, m_img)
            if fp is None:
                continue
            rows, cols = fp
            dc = sp.band_dirs(c, rows, cols).reshape(-1, 3) @ R.T.astype(np.float32)
            sel = np.nonzero(dc[:, 2] > c['cos_max'])[0]
            uv, theta = sp.project(c['cams'][cid], dc[sel].astype(np.float64))
            n = len(sel); pad = (-n) % 4096
            mx = np.pad(uv[:, 0], (0, pad), constant_values=-1).astype(np.float32).reshape(-1, 4096)
            my = np.pad(uv[:, 1], (0, pad), constant_values=-1).astype(np.float32).reshape(-1, 4096)
            interp = cv2.INTER_CUBIC if kind == 'sky' else cv2.INTER_LINEAR
            col = cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 3)[:n]
            ok = cv2.remap(m_img * 255, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).reshape(-1)[:n] > 0
            shape = (len(rows), len(cols))
            frame = np.zeros((shape[0] * shape[1], 3), np.uint8); m = np.zeros(shape[0] * shape[1], np.uint8)
            cosw = np.zeros(shape[0] * shape[1], np.float16)
            loc = sel[ok]; frame[loc] = col[ok]; m[loc] = 1; cosw[loc] = np.cos(theta[ok])
            r0 = int(rows[0])
            if kind == 'sky':
                w = m.astype(np.float32) * cosw.astype(np.float32) ** 4
                sacc[r0:r0 + shape[0], cols] += frame.reshape(*shape, 3) * w.reshape(shape)[..., None]
                sw[r0:r0 + shape[0], cols] += w.reshape(shape)
                if keep_frames:
                    out.append(dict(k=k, name=name, r0=r0, start=int(cols[0]), frame=frame.reshape(*shape, 3),
                                    m=m.reshape(shape), cos=cosw.reshape(shape)))
            else:
                w = m.astype(np.float32) * cosw.astype(np.float32) ** 4
                tree[r0:r0 + shape[0], cols] += frame.reshape(*shape, 3) * w.reshape(shape)[..., None]
                tw[r0:r0 + shape[0], cols] += w.reshape(shape)
    return out, tree, tw, sacc, sw


def label_region(labels, k, W, nb, pad):
    """Rows and columns (at width W, band height nb) covering where `labels` (a smaller label map) names
    frame k, grown by `pad` px at W. Columns may wrap around; returns None if k labels nothing."""
    nbs, Ws = labels.shape
    reg = (labels == k).astype(np.uint8)
    if not reg.any():
        return None
    ps = int(np.ceil(pad * Ws / W)) + 1
    wide = np.concatenate([reg[:, -ps:], reg, reg[:, :ps]], 1)
    reg = cv2.dilate(wide, np.ones((2 * ps + 1, 2 * ps + 1), np.uint8))[:, ps:-ps] > 0
    ri = np.nonzero(reg.any(1))[0]
    r0 = int(ri[0] * nb // nbs); r1 = min(nb, int((ri[-1] + 1) * nb // nbs) + 1)
    ci = np.nonzero(reg.any(0))[0]
    gaps = np.diff(np.concatenate([ci, [ci[0] + Ws]]))
    j = int(np.argmax(gaps))
    if gaps[j] <= 1:
        return np.arange(r0, r1), np.arange(W)
    start = ci[(j + 1) % len(ci)]; end = ci[j] + 1  # in small columns, may wrap
    n = (end - start) % Ws or Ws
    sc = W / Ws
    c0 = int(start * sc); cn = int(np.ceil(n * sc)) + 1
    return np.arange(r0, r1), (c0 + np.arange(min(cn, W))) % W


def score_stack(frames, W, nb, ids=None):
    """Best facing score (cos) and the index of that frame per pixel, over frames[ids]."""
    best = np.zeros((nb, W), np.float32); lab = np.full((nb, W), -1, np.int32)
    for i in (range(len(frames)) if ids is None else ids):
        f = frames[i]; cols = cols_of(f, W); h = f['frame'].shape[0]
        s = f['m'] * f['cos'].astype(np.float32)
        sub = best[f['r0']:f['r0'] + h][:, cols]
        win = s > sub
        sub[win] = s[win]; best[f['r0']:f['r0'] + h, cols] = sub
        ls = lab[f['r0']:f['r0'] + h][:, cols]; ls[win] = i; lab[f['r0']:f['r0'] + h, cols] = ls
    return best, lab


def pick_keys(frames, best, W, nb, tol, step=2):
    """Greedy: few frames such that every seen pixel has one within `tol` of its best cos."""
    need = best[::step, ::step] > 0
    good = []
    for f in frames:
        g = np.zeros((nb, W), bool); cols = cols_of(f, W); h = f['frame'].shape[0]
        s = f['m'] * f['cos'].astype(np.float32)
        sub = np.zeros((h, W), bool); sub[:, cols] = s >= best[f['r0']:f['r0'] + h][:, cols] - tol
        g[f['r0']:f['r0'] + h] = sub
        good.append(g[::step, ::step] & need)
    left = need.copy(); keys = []
    while left.sum() > need.sum() * 0.002:
        gain = [int((g & left).sum()) for g in good]
        i = int(np.argmax(gain))
        if gain[i] == 0:
            break
        keys.append(i); left &= ~good[i]
    return keys


def graph_cut(frames, keys, lab, W, nb, margin, scale=1, cap=None):
    """Let each key frame's region (its label area grown by `margin` px) be re-cut by OpenCV's graph
    cut so hand-overs run where neighbouring frames agree. Frames that wrap past the right edge are
    split into two pieces so every piece sits inside the canvas."""
    imgs, corners, masks, owner = [], [], [], []
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    for i in keys:
        f = frames[i]; h, n = f['frame'].shape[:2]; cols = cols_of(f, W)
        region = (lab[f['r0']:f['r0'] + h][:, cols] == i).astype(np.uint8)
        if not region.any():
            continue
        region = cv2.dilate(region, ker) & f['m']
        if cap is not None and i != cap[0]:  # the zenith cap stays with its frame; the cut runs around it
            region[:max(0, cap[1] - f['r0'])] = 0
        split = [(0, n)] if f['start'] + n <= W else [(0, W - f['start']), (W - f['start'], n)]
        for a0, a1 in split:
            x0 = (f['start'] + a0) % W
            size = (max(1, (a1 - a0) // scale), max(1, h // scale))
            imgs.append(cv2.UMat(cv2.resize(f['frame'][:, a0:a1].astype(np.float32) / 255, size, interpolation=cv2.INTER_AREA)))
            masks.append(cv2.UMat(cv2.resize(region[:, a0:a1] * 255, size, interpolation=cv2.INTER_NEAREST)))
            corners.append((x0 // scale, f['r0'] // scale)); owner.append((i, x0, a1 - a0, f['r0'], h))
    res = cv2.detail_GraphCutSeamFinder('COST_COLOR_GRAD').find(imgs, corners, masks)
    new = np.full((nb, W), -1, np.int32)
    for (i, x0, w, r0, h), mk in zip(owner, res):
        mk = cv2.resize(cv2.UMat.get(mk), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        sub = new[r0:r0 + h, x0:x0 + w]; sub[mk] = i
    hole = (new < 0) & (lab >= 0)
    new[hole] = lab[hole]  # whatever the cut left unassigned keeps its key-frame label
    return new


def zenith_frame(frames, W, rows, cover=0.98):
    """The frame that sees the top `rows` of the panorama (the cap round the zenith) all round and most
    head-on, or None."""
    best, pick = -1.0, None
    for i, f in enumerate(frames):
        if f['r0'] > 0 or f['frame'].shape[0] < rows:
            continue
        s = np.zeros((rows, W), np.float32)
        s[:, cols_of(f, W)] = f['m'][:rows] * f['cos'][:rows].astype(np.float32)
        if (s > 0).mean() >= cover and s.mean() > best:
            best, pick = float(s.mean()), i
    return pick


def frame_labels(frames, W, nb, mode='cut', tol=0.1, margin=None, zenith=80.0, log=print):
    """Frame index per panorama pixel (-1 = no sky seen). mode: best (every frame, most facing wins),
    keys (key frames only), cut (key frames + graph-cut seams).

    Above `zenith` degrees one frame takes the whole cap (0 = off). Near the pole an equirect row is a
    tiny circle, so a hand-over there shows as a hard-edged box across many columns (0022: a 3 deg patch
    at 87-89.5 deg), and the feather, in pixels, is far too narrow there to hide it."""
    t = time.time()
    best, lab = score_stack(frames, W, nb)
    if mode == 'best':
        return lab
    keys = pick_keys(frames, best, W, nb, tol)
    cap = None
    if zenith > 0:
        rows = int(round((90 - zenith) / 180 * (W // 2)))
        z = zenith_frame(frames, W, rows) if rows > 0 else None
        if z is not None:
            cap = (z, rows)
            if z not in keys:
                keys.append(z)
    _, lab = score_stack(frames, W, nb, keys)
    if cap is not None:
        top = lab[:cap[1]]; top[top >= 0] = cap[0]
        log(f'  zenith cap above {zenith:g} deg: frame {frames[cap[0]]["name"]}')
    log(f'  {len(keys)} key frames of {len(frames)} ({time.time() - t:.0f} s)')
    if mode == 'cut':
        t = time.time()
        # the cut itself runs at about 256 wide: seam_study at 4096 gave 1024 wide 970 s / score 1.75,
        # 512 wide 147 s / 1.69, 256 wide 27 s / 1.57, same fine detail
        lab = graph_cut(frames, keys, lab, W, nb, margin or max(2, W // 64), scale=max(1, W // 256), cap=cap)
        if cap is not None:
            top = lab[:cap[1]]; top[top >= 0] = cap[0]
        log(f'  graph-cut seams ({time.time() - t:.0f} s)')
    return lab


def fill_unseen(band, have, tree, tree_known, W, blur=None):
    """Fill what was never seen as sky. Where the photos show trees or ground there, use that colour
    blurred (trees are near, so their exact place depends on where you stand); small holes inside the
    sky are inpainted from the sky around them; anything else takes a wide blur of its neighbours.
    Returns the filled band (float32)."""
    import sky_panorama as sp
    blur = blur or W / 512
    nb = band.shape[0]
    known = tree_known & ~have
    out = band.astype(np.float32).copy()
    t = sp.masked_blur(tree.astype(np.float32), known.astype(np.float32), blur)
    out[known] = t[known]
    rest = ~have & ~known
    if rest.any():
        # the gap between the (eroded) sky mask and the trees goes to whichever is nearer: near the
        # trees it is tree, so no bright blur halo forms along the tree line
        d_sky = cv2.distanceTransform((~have).astype(np.uint8), cv2.DIST_L2, 3)
        d_tree = cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 3)
        treeish = rest & (d_tree <= d_sky)
        out[treeish] = t[treeish]
        rest &= ~treeish
    if rest.any():
        # holes surrounded by sky: inpaint (at 1/4 size, it is smooth anyway)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
        small = (stats[:, cv2.CC_STAT_AREA] < (W // 64) ** 2); small[0] = False
        holes = small[comp] & rest
        if holes.any():
            s = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (W // 4, nb // 4), interpolation=cv2.INTER_AREA)
            hs = cv2.dilate(cv2.resize(holes.astype(np.uint8) * 255, s.shape[1::-1], interpolation=cv2.INTER_NEAREST),
                            np.ones((3, 3), np.uint8))
            up = cv2.resize(cv2.inpaint(s, hs, 5, cv2.INPAINT_TELEA), (W, nb), interpolation=cv2.INTER_CUBIC)
            out[holes] = up[holes]
        other = rest & ~holes
        if other.any():
            wide = sp.masked_blur(out, (~other).astype(np.float32), W / 128)
            out[other] = wide[other]
    # soften only the sky / fill edge itself (a few px), so the photo-sharp sky meets the blurred
    # trees without a jagged line
    k = 2 * max(1, W // 4096) + 1
    edge = cv2.dilate(have.astype(np.uint8), np.ones((k, k), np.uint8)) != cv2.erode(have.astype(np.uint8), np.ones((k, k), np.uint8))
    soft = cv2.GaussianBlur(out, (0, 0), max(1.0, W / 4096))
    out[edge] = soft[edge]
    return out


def below_band(band, H, dark=0.6, fade=None):
    """Rows under the band (below the lowest elevation): the last rows fade into a darker ground colour."""
    nb = band.shape[0]; fade = fade or H // 16
    last = band[-8:].astype(np.float32).mean(0)
    ground = np.median(last, 0) * dark
    k = np.clip(np.arange(H - nb) / fade, 0, 1)[:, None, None]
    return np.concatenate([band.astype(np.float32), last[None] * (1 - k) + ground * k], 0)


def fill_haze(band, have, W):
    """v4/v5 fill: below the tree line carry each column's lowest sky colour down, smoothed sideways and
    fading to one haze colour; small holes above it inpainted. Returns uint8."""
    nb = band.shape[0]
    rows = np.arange(nb)[:, None]
    lowest = np.where(have.any(0), nb - 1 - np.argmax(have[::-1], 0), 0)  # last seen row per column
    tail = np.zeros((W, 3), np.float32)
    for c in range(W):
        r = lowest[c]; seg = band[max(0, r - 12):r + 1, c][have[max(0, r - 12):r + 1, c]]
        tail[c] = np.median(seg, 0) if len(seg) else 0
    sigma = W / 80; k = int(sigma * 3) * 2 + 1
    wrapped = np.concatenate([tail[-k:], tail, tail[:k]])[None]  # the panorama wraps around in longitude
    tail = cv2.GaussianBlur(wrapped, (k, 1), sigma)[0, k:-k]
    haze = np.median(tail, 0)  # fade further down toward one colour so no column streaks run to the bottom
    depth = np.clip((rows - lowest[None, :]) / max(1, nb // 12), 0, 1)[..., None]
    below = rows > lowest[None, :]
    filled = band.copy()
    grad = tail[None] * (1 - depth) + haze * depth
    filled[below] = grad[below].astype(np.uint8)
    holes = (~have) & ~below
    if holes.any():
        small = cv2.resize(filled, (W // 4, nb // 4), interpolation=cv2.INTER_AREA)
        hs = cv2.resize(holes.astype(np.uint8) * 255, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        hs = cv2.dilate(hs, np.ones((3, 3), np.uint8))
        up_fill = cv2.resize(cv2.inpaint(small, hs, 5, cv2.INPAINT_TELEA), (W, nb), interpolation=cv2.INTER_CUBIC)
        filled[holes] = up_fill[holes]
    return filled


def write_skybox(img, path, mirror=True, quality=92):
    """Save an equirect panorama (BGR, up = z) as a SuperSplat / PlayCanvas skybox. PlayCanvas puts +X
    at 1/4 width, so a scene aligned to this panorama takes it mirrored left-right. Returns `path`."""
    out = cv2.flip(img, 1) if mirror else img
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_WEBP_QUALITY, quality] if ext == '.webp' else [cv2.IMWRITE_JPEG_QUALITY, quality]         if ext in ('.jpg', '.jpeg') else []
    if not imwrite(path, out, params):
        raise OSError('could not write ' + path)
    return path


def inpaint_prep(band, have, tree, tree_known, W, horizon_row, grow=None, overlap=None):
    """Panorama and mask for an AI inpainting model. Above the horizon, what was never seen as sky is the
    model's job: it gets the haze fill as a placeholder and is marked in the mask, grown `grow` px into
    the seen sky (covers the leaf fringe at the tree line) and `overlap` px past the horizon (so the
    model blends sky into the ground instead of meeting it at a hard line). Below the horizon the
    photos' tree and ground colour is used, as in --below trees. Returns (filled uint8, mask bool)."""
    grow = grow if grow is not None else max(1, W // 1024)
    overlap = overlap if overlap is not None else max(1, W // 512)
    haze = fill_haze(band, have, W)
    trees = np.clip(fill_unseen(band, have, tree, tree_known, W), 0, 255).astype(np.uint8)
    nb = band.shape[0]
    above = (np.arange(nb) < horizon_row)[:, None]
    filled = np.where(above[..., None], haze, trees)
    unseen = ~have & (np.arange(nb) < horizon_row + overlap)[:, None]
    k = 2 * grow + 1
    mask = cv2.dilate(unseen.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    mask &= (np.arange(nb) < horizon_row + overlap)[:, None]
    return filled, mask


def soften_horizon(img, row, width):
    """Blend a hard sky/ground line at `row` over about `width` rows: a vertical blur weighted by a
    bump centred on the line."""
    if width <= 0:
        return img
    r0 = max(0, row - 2 * width); r1 = min(img.shape[0], row + 2 * width)
    part = img[r0:r1].astype(np.float32)
    blur = cv2.GaussianBlur(part, (1, 2 * int(width * 1.5) + 1), 0, sigmaY=width / 2)  # vertical only
    d = np.abs(np.arange(r0, r1) - row) / width
    w = (np.clip(1 - d, 0, 1) ** 2 * (3 - 2 * np.clip(1 - d, 0, 1)))[:, None, None]  # smoothstep bump
    out = img.astype(np.float32).copy()
    out[r0:r1] = part * (1 - w) + blur * w
    return np.clip(out, 0, 255).astype(np.uint8)


def write_inpaint_job(out, full, mask, pad=64, log=print, edge_row=None):
    """Write what an inpainting tool needs: the whole panorama and mask (white = fill), plus a strip cut to
    the masked rows (+pad) with its row offset in inpaint_job.json, since tools handle a strip of a few
    hundred rows far better than an 8K equirect. merge_inpaint.py puts either back."""
    import json
    rows = np.nonzero(mask.any(1))[0]
    r0 = max(0, int(rows[0]) - pad); r1 = min(full.shape[0], int(rows[-1]) + 1 + pad)
    imwrite(os.path.join(out, 'inpaint_input.png'), full)
    imwrite(os.path.join(out, 'inpaint_mask.png'), mask)
    W = full.shape[1]; p = W // 16  # columns repeated from the other end so the sky visibly continues
    wrap = lambda im: np.concatenate([im[:, -p:], im, im[:, :p]], 1)
    imwrite(os.path.join(out, 'inpaint_strip.png'), wrap(full[r0:r1]))
    imwrite(os.path.join(out, 'inpaint_strip_mask.png'), wrap(mask[r0:r1]))
    json.dump(dict(width=W, height=full.shape[0], strip_rows=[r0, r1], wrap=p, edge_row=edge_row,
                   masked=float((mask > 0).mean())), open(os.path.join(out, 'inpaint_job.json'), 'w'), indent=1)
    log(f'inpaint job: {np.mean(mask > 0):.1%} of the panorama masked; strip rows {r0}-{r1} '
        f'({W + 2 * p}x{r1 - r0}, {p} px repeated from the other end on each side) -> inpaint_strip.png / inpaint_strip_mask.png')


def _wrap_blur(v, s):
    """Gaussian blur along a 1D (W,) or (W, C) array that wraps around (longitude)."""
    k = int(s * 3) * 2 + 1
    v = np.asarray(v, np.float32)
    v2 = v[None] if v.ndim == 1 else v[None]
    pad = np.concatenate([v2[:, -k:], v2, v2[:, :k]], 1)
    return cv2.GaussianBlur(pad, (k, 1), s)[0, k:-k]


def distant_forest(img, mask, edge_row, height=0.2, min_deg=0.8, max_deg=10.0, haze=0.5, feather_deg=1.5,
                   ragged_deg=0.25, ground_deg=8.0, seed=0):
    """Paint a low, hazy band of distant forest on top of the horizon of a sky-to-horizon panorama.

    A compromise between filling below the tree line with the trees themselves (they look painted on
    when the camera rises, since they are near) and sky down to the horizon (bright sky then shows
    through half-transparent scene edges). The band follows the real tree line, smoothed and scaled
    down (`height` x its elevation, eased into max_deg instead of cut flat at it), takes its colour from
    the ground just under the horizon, blurred sideways so no tree shapes remain, and fades into the sky
    towards its top (`haze`, over `feather_deg`) like far-away trees do. A small irregular top
    (`ragged_deg`) keeps the edge from reading as a ruler line. Below the horizon the ground becomes a
    smooth gradient from the band colour to a dark ground colour over `ground_deg`, so no column streaks
    from the photos remain. `mask` is the inpaint mask (it starts at the real tree line).
    0022 feedback (2026-10-07): a flat top at max_deg, a 0.3 deg edge and the streaked ground stood out."""
    H, W = img.shape[:2]
    deg = H / 180
    m = mask[:edge_row] > 0
    top = np.where(m.any(0), np.argmax(m, 0), edge_row)                # real tree line, row per column
    elev = _wrap_blur((edge_row - top).astype(np.float32) / deg, W / 300)  # no single-crown notches
    x = np.maximum(height * elev, 0)
    h = max_deg * (1 - np.exp(-x / max_deg))                             # soft cap: the shape survives near max
    h = np.maximum(h, min_deg)
    rng = np.random.default_rng(seed)                                    # crowns: small, irregular ups and downs
    rag = _wrap_blur(rng.standard_normal(W), W / 1500) * 1.0
    rag += _wrap_blur(rng.standard_normal(W), W / 400) * 2.0
    rag = rag / (np.abs(rag).max() + 1e-6) * ragged_deg
    h = (h + rag) * deg                                                  # band height in rows, per column
    g0 = edge_row + max(2, H // 1000); g1 = edge_row + max(4, int(2 * deg))
    col = _wrap_blur(img[g0:g1].astype(np.float32).mean(0), W / 128)    # ground just below the horizon
    fr = max(1.0, feather_deg * deg)
    r0 = max(0, int(edge_row - h.max() - 2 * fr))
    rows = np.arange(r0, edge_row)[:, None]
    d = (edge_row - rows).astype(np.float32)                             # rows above the horizon
    part = img[r0:edge_row].astype(np.float32)
    t = np.clip(d / h[None], 0, 1)
    t = (t ** 1.5)[..., None]                                            # dense at the base, hazy higher up
    forest = col[None] * (1 - haze * t) + part * (haze * t)
    e = np.clip((h[None] - d) / fr + 0.5, 0, 1)
    alpha = (e * e * (3 - 2 * e))[..., None]                             # smoothstep top edge, fr rows wide
    out = img.astype(np.float32).copy()
    out[r0:edge_row] = part * (1 - alpha) + forest * alpha
    if ground_deg > 0:                                                   # ground: smooth, no photo streaks
        below = img[edge_row:].astype(np.float32)
        dark = np.median(below[-max(1, below.shape[0] // 4):].reshape(-1, 3), 0)
        k = np.clip(np.arange(H - edge_row) / (ground_deg * deg), 0, 1)
        k = (k * k * (3 - 2 * k))[:, None, None]
        out[edge_row:] = col[None] * (1 - k) + dark * k
    return np.clip(out, 0, 255).astype(np.uint8)

