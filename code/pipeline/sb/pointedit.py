"""희소 점 편집 (design note): the points a person deletes by hand from the sparse model, before the training.

The deletions are point3D ids in 2_pretrain\\points\\hand_edit.json. The sky and ground cuts only drop points and
keep the ids, so the same ids still name the same points after either is cut again; a new SfM renumbers them, so the
file carries the SfM model's signature and is not applied to another one. The sky cut, the ground cut and the stage
손 편집 (ptsedit: points\\hand_edit\\sparse\\0) each cut the SfM model on their own; cut_model puts them together."""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import time
from pathlib import Path

import numpy as np

_HEAD = struct.Struct("<Q3d3BdQ")       # id, xyz, rgb, error, track length; then the track (2 int32 per entry)


def read_points(points_bin: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[bytes]]:
    """(ids int64, xyz (N,3) float64, rgb (N,3) uint8, raw record per point) from a COLMAP points3D.bin."""
    b = Path(points_bin).read_bytes()
    n, = struct.unpack_from("<Q", b, 0)
    o = 8
    ids = np.empty(n, np.int64)
    xyz = np.empty((n, 3), np.float64)
    rgb = np.empty((n, 3), np.uint8)
    raws = []
    for i in range(n):
        h = _HEAD.unpack_from(b, o)
        end = o + _HEAD.size + 8 * h[8]
        ids[i], xyz[i], rgb[i] = h[0], h[1:4], h[4:7]
        raws.append(b[o:end])
        o = end
    return ids, xyz, rgb, raws


def read_cameras_up(images_bin: Path) -> tuple[np.ndarray, np.ndarray]:
    """(centres (M,3), mean up (3,)) of the registered images: up = the cameras' -y (image up) averaged."""
    b = Path(images_bin).read_bytes()
    n, = struct.unpack_from("<Q", b, 0)
    o = 8
    C, ups = [], []
    for _ in range(n):
        _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack_from("<i4d3di", b, o)
        o += 64
        o = b.index(b"\0", o) + 1
        k, = struct.unpack_from("<Q", b, o)
        o += 8 + 24 * k
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                      [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                      [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])
        C.append(-R.T @ np.array([tx, ty, tz]))
        ups.append(-R[1])
    C = np.array(C).reshape(-1, 3)
    up = np.mean(ups, axis=0) if ups else np.array([0.0, 0.0, 1.0])
    return C, up / max(np.linalg.norm(up), 1e-9)


def image_names(images_bin: Path) -> list[str]:
    """The registered images' names (relative to the images folder SfM read), in the file's order."""
    b = Path(images_bin).read_bytes()
    n, = struct.unpack_from("<Q", b, 0)
    o, out = 8, []
    for _ in range(n):
        o += 64
        end = b.index(b"\0", o)
        out.append(b[o:end].decode("utf-8", "replace").replace("\\", "/"))
        k, = struct.unpack_from("<Q", b, end + 1)
        o = end + 9 + 24 * k
    return out


def signature(points_bin: Path) -> str:
    """Which SfM model the ids belong to: the hash of its points3D.bin."""
    h = hashlib.sha1()
    with open(points_bin, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def ids_hash(ids) -> str:
    return hashlib.sha1(np.array(sorted(ids), np.int64).tobytes()).hexdigest()[:16]


def write_model(src: Path, out: Path, deleted: set[int], removed_ply: Path | None = None) -> tuple[int, int]:
    """src model without the *deleted* ids into out (cameras.bin, images.bin copied: images.bin still lists the
    ids in its tracks, as the sky and ground cuts leave it). Returns (before, after)."""
    ids, xyz, rgb, raws = read_points(src / "points3D.bin")
    gone = np.isin(ids, np.fromiter(deleted, np.int64, len(deleted))) if deleted else np.zeros(len(ids), bool)
    out.mkdir(parents=True, exist_ok=True)
    for fn in ("cameras.bin", "images.bin"):
        shutil.copy2(src / fn, out / fn)
    with open(out / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", int((~gone).sum())))
        for r, g in zip(raws, gone):
            if not g:
                f.write(r)
    if removed_ply is not None:
        write_ply(removed_ply, xyz[gone], rgb[gone])
    return len(ids), int((~gone).sum())


def without_images(src: Path, out: Path, names: set[str]) -> int:
    """*src* model into *out* without the images *names* (시험 뷰): images.bin drops them, cameras.bin and
    points3D.bin are copied as they are (the points' tracks still name them, as COLMAP readers that only read the
    points' xyz and colour do not mind). Returns how many images were dropped."""
    b = (src / "images.bin").read_bytes()
    n, = struct.unpack_from("<Q", b, 0)
    o, keep = 8, []
    for _ in range(n):
        end = b.index(b"\0", o + 64)
        k, = struct.unpack_from("<Q", b, end + 1)
        nxt = end + 9 + 24 * k
        if b[o + 64:end].decode("utf-8", "replace").replace("\\", "/") not in names:
            keep.append(b[o:nxt])
        o = nxt
    out.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():             # gauge.txt · rigs.txt too: Spirula reads the model's gauge
        if p.is_file() and p.name != "images.bin":
            shutil.copy2(p, out / p.name)
    (out / "images.bin").write_bytes(struct.pack("<Q", len(keep)) + b"".join(keep))
    return n - len(keep)


def _ids(points_bin: Path) -> np.ndarray:
    """The point ids alone (read_points without the records)."""
    b = Path(points_bin).read_bytes()
    n, = struct.unpack_from("<Q", b, 0)
    out, o = np.empty(n, np.int64), 8
    for i in range(n):
        h = _HEAD.unpack_from(b, o)
        out[i] = h[0]
        o += _HEAD.size + 8 * h[8]
    return out


def cut_model(L, sky: bool, hand: bool = False) -> Path:
    """The SfM model without what the sky cut, the ground cut and (*hand*) the hand edits each dropped (each cuts
    it on its own, so any can run first or again alone; 10-22 user). Two or more there: written to
    points\\cut\\sparse\\0 (with the hand edits points\\cut_all) and kept while none changes. One: that one. None:
    the SfM model. The point editor reads it without the hand edits, the training view with them."""
    raw = L.sparse / "0"
    cuts = [p for p in ((L.sky_sparse / "0") if sky else None, L.ground_sparse / "0",
                        (L.edit_sparse / "0") if hand else None)
            if p is not None and (p / "points3D.bin").is_file()]
    if len(cuts) < 2:
        return cuts[0] if cuts else raw
    home = L.points / "cut_all" if hand else L.cut_sparse.parent
    out = home / "sparse" / "0"
    stamp = {str(p): [p.joinpath("points3D.bin").stat().st_size, p.joinpath("points3D.bin").stat().st_mtime_ns]
             for p in (raw, *cuts)}
    info = home / "cut.json"                           # beside, not in sparse\0 (the trainer reads that folder)
    try:
        if (out / "points3D.bin").is_file() and json.loads(info.read_text(encoding="utf-8")) == stamp:
            return out
    except (OSError, ValueError):
        pass
    keep = _ids(cuts[0] / "points3D.bin")
    for p in cuts[1:]:
        keep = np.intersect1d(keep, _ids(p / "points3D.bin"))
    gone = set(np.setdiff1d(_ids(raw / "points3D.bin"), keep).tolist())
    write_model(raw, out, gone)
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps(stamp), encoding="utf-8")
    return out


def write_ply(path: Path, X: np.ndarray, rgb: np.ndarray) -> None:
    v = np.empty(len(X), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = X.T.astype(np.float32)
    v["red"], v["green"], v["blue"] = rgb.T
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                 % len(X)).encode())
        f.write(v.tobytes())


class EditLog:
    """The deleted ids and the edits that made them. Each edit is {"kind": "del" | "restore", "ids": [...], "at"}
    with only the ids it changed, so undoing it is the reverse. The edits are saved too, so the list (and undo)
    is there again when the window opens later."""

    def __init__(self, sfm: str = "", deleted=(), ops=None):
        self.sfm = sfm
        self.deleted: set[int] = set(int(i) for i in deleted)
        self.ops: list[dict] = list(ops or [])
        self.undone: list[dict] = []

    @classmethod
    def load(cls, path: Path) -> "EditLog | None":
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return cls(d.get("sfm", ""), d.get("deleted") or (), d.get("ops"))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"sfm": self.sfm, "deleted": sorted(self.deleted), "ops": self.ops},
                                  ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)

    def _apply(self, op: dict, forward: bool = True) -> None:
        ids = op["ids"]
        if (op["kind"] == "del") == forward:
            self.deleted.update(ids)
        else:
            self.deleted.difference_update(ids)

    def _push(self, kind: str, ids) -> dict | None:
        ids = [int(i) for i in ids]
        ids = [i for i in ids if (i in self.deleted) != (kind == "del")]
        if not ids:
            return None
        op = {"kind": kind, "ids": sorted(set(ids)), "at": time.strftime("%H:%M:%S")}
        self._apply(op)
        self.ops.append(op)
        self.undone.clear()
        return op

    def delete(self, ids) -> dict | None:
        return self._push("del", ids)

    def restore(self, ids) -> dict | None:
        return self._push("restore", ids)

    def restore_op(self, i: int) -> dict | None:
        """Bring back what edit *i* deleted (those of its ids still deleted), as a new edit."""
        op = self.ops[i]
        return self.restore(op["ids"]) if op["kind"] == "del" else None

    def restore_all(self) -> dict | None:
        return self.restore(list(self.deleted))

    def undo(self) -> dict | None:
        if not self.ops:
            return None
        op = self.ops.pop()
        self._apply(op, forward=False)
        self.undone.append(op)
        return op

    def redo(self) -> dict | None:
        if not self.undone:
            return None
        op = self.undone.pop()
        self._apply(op)
        self.ops.append(op)
        return op


# 점 미리보기 PLY (10-28): the points in the SfM frame for a viewer, under 2_pretrain\points\preview, as
# XYZ + RGB point PLY (point viewers open them; before, each point was written as a small splat)
PREVIEW_COLOURS = {"sky": (59, 130, 246), "ground": (249, 115, 22), "hand": (239, 68, 68)}   # 파랑 · 주황 · 빨강
PREVIEW_README = """점 미리보기 (배치 도구가 만듦, 점 PLY를 읽는 뷰어로 열기)

정합 좌표 그대로인 점들입니다 (XYZ + RGB 점 PLY).

1_sfm.ply        정합(SfM)이 만든 점 전부, 처음 그대로
2_cuts.ply       1과 같은 점, 학습 전에 빠지는 점만 색칠:
                   파랑 = 하늘 점 거르기가 뺀 점
                   주황 = 지표면 아래 점 지우기가 뺀 점
                   빨강 = 점 편집(손 편집)에서 지운 점
3_hand_edit.ply  세 단계가 다 뺀 뒤 남은 점 = 학습이 받는 정합 점 (손 편집이 끝난 뒤 생김)
4_seed.ply       깊이 시작점: 3에 기하 맵 깊이로 더한 점까지, 학습의 실제 시작점 (깊이 시작점이 켜졌을 때만)

이 폴더는 끝난 작업 카드의 [폴더]를 누르거나 단계가 끝날 때마다 다시 씁니다.
"""


def write_previews(L, sky: bool, done: set[str]) -> list[Path]:
    """1_sfm.ply: the SfM points as they came. 2_cuts.ply: the same points, the ones the sky cut, the ground cut
    and the hand edits dropped painted (PREVIEW_COLOURS). 3_hand_edit.ply: what is left after 손 편집 (once it is in
    *done*). 4_seed.ply: the training's start points with the depth ones (once 깊이 시작점 is). Rewritten each time,
    with README.txt saying which is which."""
    raw = L.sparse / "0" / "points3D.bin"
    if not raw.is_file():
        return []
    out = L.points / "preview"
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(PREVIEW_README, encoding="utf-8-sig")
    ids, X, rgb, _ = read_points(raw)
    write_ply(out / "1_sfm.ply", X, rgb)
    paint = rgb.copy()
    for name, model in (("sky", L.sky_sparse / "0" if sky else None), ("ground", L.ground_sparse / "0"),
                        ("hand", L.edit_sparse / "0")):
        if model is not None and (model / "points3D.bin").is_file():
            paint[~np.isin(ids, _ids(model / "points3D.bin"))] = PREVIEW_COLOURS[name]
    written = [out / "1_sfm.ply", out / "2_cuts.ply"]
    write_ply(written[1], X, paint)
    if "ptsedit" in done:
        k, Xk, rk, _ = read_points(cut_model(L, sky, hand=True) / "points3D.bin")
        write_ply(out / "3_hand_edit.ply", Xk, rk)
        written.append(out / "3_hand_edit.ply")
    if "seedpts" in done and L.seed_ply.is_file():
        shutil.copyfile(L.seed_ply, out / "4_seed.ply")        # already XYZ + RGB
        written.append(out / "4_seed.ply")
    return written