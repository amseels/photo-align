"""Core logic: scanning, change detection, grouping, crop geometry, export.

Coordinate convention
---------------------
Every photo belongs to a *position* (category). Each position k has a
similarity transform M_k (2x3, full-resolution pixels) that maps a point in
reference coordinates to where that point appears in photos of position k:

    img = M_k @ [x_ref, y_ref, 1]

The reference position (the one holding the first photo) has M = identity.
The "important box" lives in reference coordinates and is shared by all
positions, so after cropping it lands on the same pixels in every photo.

Two crop modes:
  * "crop"     – pure cropping, no pixel is changed. Each position is moved by
                 the integer shift M_k gives at the box centre. If the camera
                 zoom/rotation changed, the edges of the crop stay slightly
                 misaligned; that error is reported.
  * "resample" – positions whose scale/rotation differ are warped (Lanczos)
                 onto the reference geometry, output as TIFF. Positions that
                 are a pure integer shift are still cropped without resampling.

All pixel work uses the *stored* image orientation (EXIF orientation is
ignored while measuring and cropping; it is copied into the output, so
viewers rotate results exactly like they rotate the originals).
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

IMG_EXTS = {".jpg", ".jpeg", ".jpe", ".tif", ".tiff", ".png"}

COARSE_FLAG = cv2.IMREAD_REDUCED_GRAYSCALE_8   # consecutive comparison (fast)
FEAT_FLAG = cv2.IMREAD_REDUCED_GRAYSCALE_4     # feature matching
FEAT_SCALE = 4
VIEW_FLAG = cv2.IMREAD_REDUCED_COLOR_4         # display in the UI
VIEW_SCALE = 4

WORKERS = max(1, min(8, (os.cpu_count() or 2)))


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@dataclass
class Photo:
    path: Path
    width: int
    height: int
    size_bytes: int
    is_jpeg: bool
    time: datetime
    mcu: tuple[int, int] = (8, 8)
    gap_s: float | None = None                  # pause since the previous photo
    shift_prev: tuple[float, float] | None = None  # coarse shift vs previous photo
    change_prev: float | None = None            # max displacement vs previous (px), if checked
    response_prev: float | None = None
    checked: bool = False                       # verified with feature matching
    pos: int = 0
    thumb: np.ndarray | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return self.path.name


@dataclass
class Position:
    pid: int
    M: np.ndarray                     # 2x3, reference -> this position (full-res px)
    label: str = ""
    inliers: int = 0
    edited: bool = False
    M_auto: np.ndarray | None = None  # whole-photo measurement; box alignment always starts from it

    def __post_init__(self):
        if self.M_auto is None:
            self.M_auto = self.M.copy()

    @property
    def scale(self) -> float:
        return float(math.hypot(self.M[0, 0], self.M[1, 0]))

    @property
    def angle(self) -> float:
        return float(math.degrees(math.atan2(self.M[1, 0], self.M[0, 0])))

    def apply(self, pts) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        return pts @ self.M[:, :2].T + self.M[:, 2]

    def shift_at(self, c) -> tuple[int, int]:
        q = self.apply([c])[0]
        return int(round(q[0] - c[0])), int(round(q[1] - c[1]))

    def inverse(self) -> np.ndarray:
        return cv2.invertAffineTransform(self.M)

    def nudge(self, dx: float, dy: float):
        self.M = self.M.copy()
        self.M[0, 2] += dx
        self.M[1, 2] += dy
        self.edited = True


IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def imread(path: Path, flags: int) -> np.ndarray:
    """cv2.imread that also works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"Tidak bisa membaca {path}")
    return img


def read_meta(path: Path) -> Photo:
    with Image.open(path) as im:
        w, h = im.size
        t = None
        try:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)
            s = sub.get(36867) or exif.get(306)
            if s:
                t = datetime.strptime(str(s).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
                ss = sub.get(37521)  # SubSecTimeOriginal
                if ss:
                    try:
                        t = t.replace(microsecond=int(float("0." + str(ss).strip("\x00 ")) * 1e6))
                    except ValueError:
                        pass
        except Exception:
            t = None
        is_jpeg = im.format in ("JPEG", "MPO")
        mcu = (8, 8)
        if is_jpeg and getattr(im, "layer", None):
            mcu = (8 * max(l[1] for l in im.layer), 8 * max(l[2] for l in im.layer))
    st = path.stat()
    if t is None:
        t = datetime.fromtimestamp(st.st_mtime)
    return Photo(path=path, width=w, height=h, size_bytes=st.st_size,
                 is_jpeg=is_jpeg, time=t, mcu=mcu)


# --------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------
def _prep(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    f -= cv2.GaussianBlur(f, (0, 0), max(2.0, min(f.shape) / 60.0))
    return f


_win: dict = {}


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy, response): content at p in `a` is at p + (dx, dy) in `b`."""
    key = (a.shape[1], a.shape[0])
    if key not in _win:
        _win[key] = cv2.createHanningWindow(key, cv2.CV_32F)
    (dx, dy), r = cv2.phaseCorrelate(_prep(a), _prep(b), _win[key])
    return float(dx), float(dy), float(r)


_sift = None


def features(img: np.ndarray):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=5000)
    return _sift.detectAndCompute(img, None)


def similarity(fa, fb, scale: float) -> tuple[np.ndarray | None, int]:
    """Similarity transform (full-res px) mapping image a -> image b."""
    ka, da = fa
    kb, db = fb
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return None, len(good)
    pa = (np.float32([ka[m.queryIdx].pt for m in good]) + 0.5) * scale - 0.5
    pb = (np.float32([kb[m.trainIdx].pt for m in good]) + 0.5) * scale - 0.5
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                         ransacReprojThreshold=1.5 * scale,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return None, 0
    n_in = int(inl.sum())
    if n_in < 12:
        return None, n_in
    # least-squares polish on inliers
    sel = inl.ravel().astype(bool)
    M2, _ = cv2.estimateAffinePartial2D(pa[sel], pb[sel], method=cv2.LMEDS)
    return (M2 if M2 is not None else M), n_in


def compose(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return A∘B (apply B, then A)."""
    A3 = np.vstack([A, [0, 0, 1]])
    B3 = np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def max_disp(M1: np.ndarray, M2: np.ndarray, W: int, H: int) -> float:
    """Largest distance between where M1 and M2 put the image corners/centre."""
    pts = np.array([[0, 0], [W, 0], [0, H], [W, H], [W / 2, H / 2]], dtype=np.float64)
    a = pts @ M1[:, :2].T + M1[:, 2]
    b = pts @ M2[:, :2].T + M2[:, 2]
    return float(np.max(np.hypot(*(a - b).T)))


def _tiny(img: np.ndarray, width=200) -> np.ndarray:
    h = int(round(img.shape[0] * width / img.shape[1]))
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)


class Cancelled(Exception):
    pass


@dataclass
class AnalysisSettings:
    tol_px: float = 4.0     # displacement (full-res px, anywhere in the frame) = "position changed"
    gap_min: float = 5.0    # pause (minutes) that hints at a battery change


def analyse(paths: list[Path], st: AnalysisSettings, progress=None, cancelled=lambda: False):
    """Detect position changes and group photos into positions.

    1. Fast pass: every photo decoded at 1/8, phase-correlated with the previous one.
    2. Suspicious pairs (long pause, visible shift, weak correlation) are
       checked with SIFT at 1/4 scale, which also catches zoom/rotation.
    3. Each run of photos gets a transform vs. the first photo; runs with the
       same transform are merged into one position.
    Returns (photos, positions, warnings).
    """
    warnings: list[str] = []

    def report(frac, msg):
        if progress:
            progress(frac, msg)
        if cancelled():
            raise Cancelled()

    report(0, "Membaca metadata…")
    with ThreadPoolExecutor(WORKERS) as ex:
        photos = list(ex.map(read_meta, paths))
    photos.sort(key=lambda p: (p.time, p.name))

    sizes = {(p.width, p.height) for p in photos}
    if len(sizes) > 1:
        common = max(sizes, key=lambda s: sum((p.width, p.height) == s for p in photos))
        odd = [p for p in photos if (p.width, p.height) != common]
        warnings.append(f"{len(odd)} foto beda resolusi dan diabaikan: "
                        + ", ".join(p.name for p in odd[:5]) + ("…" if len(odd) > 5 else ""))
        photos = [p for p in photos if (p.width, p.height) == common]
    if not photos:
        return [], [], warnings + ["Tidak ada foto yang bisa diproses."]

    W, H = photos[0].width, photos[0].height
    n = len(photos)
    for i in range(1, n):
        photos[i].gap_s = (photos[i].time - photos[i - 1].time).total_seconds()

    # 1) coarse pass
    prev = None
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, img in enumerate(ex.map(lambda p: imread(p.path, COARSE_FLAG), photos)):
            s = W / img.shape[1]
            photos[i].thumb = _tiny(img)
            if prev is not None:
                dx, dy, r = phase_shift(prev, img)
                photos[i].shift_prev = (dx * s, dy * s)
                photos[i].response_prev = r
            prev = img
            report(0.02 + 0.68 * (i + 1) / n, f"Membandingkan foto {i + 1}/{n}")
    del prev

    # 2) verify suspicious pairs with features
    gap_s = st.gap_min * 60
    suspects = [i for i in range(1, n)
                if (photos[i].gap_s or 0) >= gap_s
                or math.hypot(*photos[i].shift_prev) > st.tol_px / 2
                or (photos[i].response_prev or 0) < 0.5]
    feat_cache: dict[int, tuple] = {}

    def feat(i):
        if i not in feat_cache:
            feat_cache[i] = features(imread(photos[i].path, FEAT_FLAG))
        return feat_cache[i]

    changes = set()
    for k, i in enumerate(suspects):
        M, n_in = similarity(feat(i - 1), feat(i), FEAT_SCALE)
        p = photos[i]
        p.checked = True
        if M is None:
            p.change_prev = float("inf")
            changes.add(i)
        else:
            p.change_prev = max_disp(IDENTITY, M, W, H)
            if p.change_prev > st.tol_px:
                changes.add(i)
        for j in [j for j in feat_cache if j < i - 1]:
            del feat_cache[j]
        report(0.70 + 0.15 * (k + 1) / max(1, len(suspects)), f"Memeriksa perubahan {k + 1}/{len(suspects)}")

    # 3) transform of each run vs. the first photo, then merge runs
    starts = [0] + sorted(changes)
    ref_feat = feat_cache.get(0) or features(imread(photos[0].path, FEAT_FLAG))
    run_M, run_inl = [], []
    for k, s in enumerate(starts):
        if k == 0:
            run_M.append(IDENTITY.copy()); run_inl.append(0)
        else:
            M, n_in = similarity(ref_feat, feat(s), FEAT_SCALE)
            if M is None:
                warnings.append(f"Tidak bisa mencocokkan {photos[s].name} dengan foto pertama; "
                                "posisinya dianggap sama, cek & koreksi manual.")
                M = IDENTITY.copy()
            run_M.append(M); run_inl.append(n_in)
        report(0.85 + 0.15 * (k + 1) / len(starts), f"Menyelaraskan posisi {k + 1}/{len(starts)}")

    clusters: list[list[int]] = []
    for k, M in enumerate(run_M):
        for c in clusters:
            if max_disp(run_M[c[0]], M, W, H) <= st.tol_px:
                c.append(k)
                break
        else:
            clusters.append([k])

    bounds = starts + [n]
    positions = []
    for pid, c in enumerate(clusters):
        M = IDENTITY.copy() if pid == 0 else np.mean([run_M[k] for k in c], axis=0)
        positions.append(Position(pid=pid, M=M, inliers=max(run_inl[k] for k in c)))
        for k in c:
            for i in range(bounds[k], bounds[k + 1]):
                photos[i].pos = pid
    relabel(positions)
    return photos, positions, warnings


def relabel(positions: list[Position]):
    for i, p in enumerate(positions):
        p.label = "Posisi " + (chr(ord("A") + i) if i < 26 else str(i + 1))


def detect_panel(photo: Photo) -> tuple[int, int, int, int] | None:
    """Find the bright, finely textured experiment panel (e.g. speckle pattern).

    Returns its bounding box in full-res image coordinates, or None.
    """
    img = imread(photo.path, COARSE_FLAG).astype(np.float32)
    s = photo.width / img.shape[1]
    hp = img - cv2.GaussianBlur(img, (0, 0), 3)
    energy = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 6))
    mean = cv2.GaussianBlur(img, (0, 0), 6)

    def otsu(a):
        a8 = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.threshold(a8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    m = (otsu(energy) & otsu(mean)).astype(np.float32)

    def longest_run(frac, thr):
        best, start = (0, 0, 0), None
        for i, v in enumerate(list(frac > thr) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start > best[0]:
                    best = (i - start, start, i)
                start = None
        return best[1], best[2]

    x0, x1 = longest_run(m.mean(0), 0.5)
    if x1 - x0 < 4:
        return None
    y0, y1 = longest_run(m[:, x0:x1].mean(1), 0.5)
    if y1 - y0 < 4:
        return None
    x0, x1 = longest_run(m[y0:y1].mean(0), 0.7)
    if x1 - x0 < 4:
        return None
    y0, y1 = longest_run(m[:, x0:x1].mean(1), 0.7)
    if (x1 - x0) * (y1 - y0) < 0.1 * m.size:
        return None
    return int(x0 * s), int(y0 * s), int(x1 * s), int(y1 * s)


_feat_cache: dict = {}
_feat_lock = __import__("threading").Lock()


def photo_features(photo: Photo):
    """SIFT keypoints (full-res coordinates) and descriptors of a photo, cached."""
    with _feat_lock:
        if photo.path in _feat_cache:
            return _feat_cache[photo.path]
    img = imread(photo.path, FEAT_FLAG)
    s = photo.width / img.shape[1]
    kp, desc = features(img)
    pts = (np.float32([k.pt for k in kp]) + 0.5) * s - 0.5 if kp else np.zeros((0, 2), np.float32)
    with _feat_lock:
        _feat_cache[photo.path] = (pts, desc, s)
        while len(_feat_cache) > 64:
            _feat_cache.pop(next(iter(_feat_cache)))
    return pts, desc, s


def _inside(pts, rect):
    x0, y0, x1, y1 = rect
    return (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)


def _bbox(pts):
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def align_in_box(ref: Photo, ref_M: np.ndarray, photo: Photo, base_M: np.ndarray, box):
    """Refine the *shift* of a position using only what is inside the important box.

    Scale and rotation stay as measured on the whole photo (base_M): a small box
    holds too little detail to measure them reliably. Each feature match inside
    the box votes for a shift; the consensus is applied. Returns
    (M, n_agreeing_matches) or (None, n) when the box content is not reliable.
    """
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], np.float64)
    pa, da, s = photo_features(ref)
    pb, db, _ = photo_features(photo)
    if da is None or db is None:
        return None, 0
    ra = _bbox(corners @ ref_M[:, :2].T + ref_M[:, 2])
    rb = _bbox(corners @ base_M[:, :2].T + base_M[:, 2])
    pad = 0.02 * max(photo.width, photo.height) + 40   # largest correction we accept
    rb = (rb[0] - pad, rb[1] - pad, rb[2] + pad, rb[3] + pad)
    ia, ib = _inside(pa, ra), _inside(pb, rb)
    if ia.sum() < 15 or ib.sum() < 15:
        return None, 0
    pa, da, pb, db = pa[ia], da[ia], pb[ib], db[ib]
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 15:
        return None, len(good)
    A = np.float64([pa[m.queryIdx] for m in good])
    B = np.float64([pb[m.trainIdx] for m in good])
    # where base_M predicts each reference feature to be in this photo
    A_ref = A @ cv2.invertAffineTransform(ref_M)[:, :2].T + cv2.invertAffineTransform(ref_M)[:, 2]
    pred = A_ref @ base_M[:, :2].T + base_M[:, 2]
    r = B - pred
    tol = 2.0 * s
    # consensus: the shift most matches agree on (histogram-free mode search)
    best_cnt, best_c = 0, None
    for c in r[:: max(1, len(r) // 300)]:
        cnt = int((np.hypot(*(r - c).T) < tol).sum())
        if cnt > best_cnt:
            best_cnt, best_c = cnt, c
    sel = np.hypot(*(r - best_c).T) < tol
    if sel.sum() < 15 or sel.sum() < 0.3 * len(r):
        return None, int(sel.sum())
    delta = r[sel].mean(axis=0)
    if np.hypot(*delta) > pad:
        return None, int(sel.sum())
    M = base_M.copy()
    M[:, 2] += delta
    return M, int(sel.sum())


def box_disp(M1: np.ndarray, M2: np.ndarray, box) -> float:
    """Largest difference between two transforms over the box corners/centre."""
    x0, y0, x1, y1 = box
    pts = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1], [(x0 + x1) / 2, (y0 + y1) / 2]], np.float64)
    a = pts @ M1[:, :2].T + M1[:, 2]
    b = pts @ M2[:, :2].T + M2[:, 2]
    return float(np.max(np.hypot(*(a - b).T)))


def align_photo(ref: Photo, photo: Photo) -> np.ndarray | None:
    M, _ = similarity(features(imread(ref.path, FEAT_FLAG)),
                      features(imread(photo.path, FEAT_FLAG)), FEAT_SCALE)
    return M


# --------------------------------------------------------------------------
# Crop geometry
# --------------------------------------------------------------------------
@dataclass
class CropPlan:
    mode: str                                   # "crop" | "resample"
    w: int
    h: int
    ref_origin: tuple[float, float]             # top-left of the crop in reference coords
    origins: dict[int, tuple[int, int]]         # pid -> integer crop origin (crop-only positions)
    warp: dict[int, np.ndarray]                 # pid -> 2x3 map output px -> source px (resampled positions)
    edge_err: dict[int, float]                  # pid -> worst misalignment inside the crop (px)
    margins: tuple[int, int, int, int]
    margin_ok: bool
    lossless_jpeg: bool
    offcenter: tuple[float, float] = (0.0, 0.0)  # how far the box centre sits from the crop centre (px)


def _place(c: float, need_half: float, lo: float, hi: float) -> tuple[float, float]:
    """One axis of the crop: (start, size) inside [lo, hi].

    Preferred: the biggest crop with c exactly in the middle. If that crop
    would be too small to hold the box plus margin (box near the edge of a
    photo), keep the box + margin and move the crop off-centre as little as
    possible instead of giving up.
    """
    centred = min(c - lo, hi - c)
    if centred >= need_half:
        return c - centred, 2 * centred
    size = min(2 * need_half, hi - lo)
    start = min(max(c - size / 2, lo), hi - size)
    return start, size
def _is_int_shift(M: np.ndarray, tol=0.02) -> bool:
    return (abs(M[0, 0] - 1) < 1e-6 and abs(M[1, 1] - 1) < 1e-6 and abs(M[0, 1]) < 1e-6
            and abs(M[1, 0]) < 1e-6 and abs(M[0, 2] - round(M[0, 2])) < tol
            and abs(M[1, 2] - round(M[1, 2])) < tol)


def overlap_box(positions: list[Position], W: int, H: int):
    """Axis-aligned region (reference coords) that every position actually sees."""
    x0, y0, x1, y1 = -1e18, -1e18, 1e18, 1e18
    for p in positions:
        corners = cv2.transform(np.array([[[0, 0], [W, 0], [0, H], [W, H]]], np.float64),
                                p.inverse())[0]
        xs, ys = sorted(corners[:, 0]), sorted(corners[:, 1])
        x0, x1 = max(x0, xs[1]), min(x1, xs[2])
        y0, y1 = max(y0, ys[1]), min(y1, ys[2])
    return int(math.ceil(x0)), int(math.ceil(y0)), int(math.floor(x1)), int(math.floor(y1))


def default_box(positions, W, H, margin, mode="crop", mcu=None):
    """Area seen by every photo, shrunk by `margin` so the crop keeps a border around it."""
    ov = overlap_box(positions, W, H)
    pl = plan_crop(positions, W, H, ov, 0, mode, mcu)
    if pl is None:
        return ov
    rx, ry = pl.ref_origin
    x0, y0, x1, y1 = rx, ry, rx + pl.w, ry + pl.h
    m = margin + 1
    if x1 - x0 > 4 * m and y1 - y0 > 4 * m:
        return int(math.ceil(x0 + m)), int(math.ceil(y0 + m)), int(x1 - m), int(y1 - m)
    return int(x0), int(y0), int(x1), int(y1)


def _edge_error(p: Position, ref_rect, origin) -> float:
    """Worst gap between where content really is and where a plain crop puts it."""
    rx, ry, w, h = ref_rect
    us = np.array([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]], np.float64)
    true = p.apply(us + [rx, ry])
    got = us + origin
    return float(np.max(np.hypot(*(true - got).T)))


def plan_crop(positions: list[Position], W: int, H: int, box, margin: int,
              mode: str = "crop", mcu: tuple[int, int] | None = None) -> CropPlan | None:
    """Biggest crop (= least cut away) that is identical for every position and
    has the important box in its centre. If the box is too close to the edge of
    a photo for that, the crop still keeps the box + margin and sits as close to
    centred as possible (reported in `offcenter`). None only if the photos share
    no common area at all."""
    if not positions:
        return None
    bx0, by0, bx1, by1 = box
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    need_x, need_y = (bx1 - bx0) / 2 + margin, (by1 - by0) / 2 + margin
    pos0 = positions[0]

    if mode == "resample":
        def fits_rect(x0, y0, x1, y1):
            rect = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], np.float64)
            for p in positions:
                q = p.apply(rect)
                if q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() > W or q[:, 1].max() > H:
                    return False
            return True

        def fits(hw, hh):
            return fits_rect(cx - hw, cy - hh, cx + hw, cy + hh)

        def search(fixed_other, horizontal):
            lo, hi = 0.0, float(max(W, H))
            for _ in range(40):
                mid = (lo + hi) / 2
                ok = fits(mid, fixed_other) if horizontal else fits(fixed_other, mid)
                lo, hi = (mid, hi) if ok else (lo, mid)
            return lo
        hw, hh = search(1, True), 0
        hh = search(hw, False)
        hw = search(hh, True)
        if hw >= need_x and hh >= need_y:
            x0, y0, w, h = cx - hw, cy - hh, 2 * hw, 2 * hh
        else:
            ox0, oy0, ox1, oy1 = overlap_box(positions, W, H)
            if ox1 - ox0 < 16 or oy1 - oy0 < 16:
                return None
            x0, w = (cx - hw, 2 * hw) if hw >= need_x else _place(cx, need_x, ox0, ox1)
            y0, h = (cy - hh, 2 * hh) if hh >= need_y else _place(cy, need_y, oy0, oy1)
            for _ in range(200):  # the overlap box is approximate under rotation: shrink until it fits
                if fits_rect(x0, y0, x0 + w, y0 + h):
                    break
                x0, y0, w, h = x0 + 1, y0 + 1, w - 2, h - 2
        w, h = int(math.floor(w)), int(math.floor(h))
        if w < 16 or h < 16:
            return None
        rx, ry = x0, y0
        # snap the reference crop to whole pixels so the reference stays a pure crop
        rx, ry = math.floor(rx + 0.5), math.floor(ry + 0.5)
        rx = min(max(rx, 0), W - w) if _is_int_shift(pos0.M) else rx
        ry = min(max(ry, 0), H - h) if _is_int_shift(pos0.M) else ry
        origins, warp, err = {}, {}, {}
        for p in positions:
            T = compose(p.M, np.array([[1.0, 0, rx], [0, 1.0, ry]]))  # output px -> source px
            if _is_int_shift(T):
                ox, oy = int(round(T[0, 2])), int(round(T[1, 2]))
                if 0 <= ox <= W - w and 0 <= oy <= H - h:
                    origins[p.pid] = (ox, oy)
                    err[p.pid] = 0.0
                    continue
            warp[p.pid] = T
            err[p.pid] = 0.0
        margins = (int(bx0 - rx), int(by0 - ry), int(rx + w - bx1), int(ry + h - by1))
        off = (rx + w / 2 - cx, ry + h / 2 - cy)
        return CropPlan(mode, w, h, (rx, ry), origins, warp, err, margins,
                        min(margins) >= margin, False, off)

    # ---- crop-only: each position moved by its integer shift at the box centre
    shifts = {p.pid: p.shift_at((cx, cy)) for p in positions}
    # where the crop may lie (reference coords) so it stays inside every photo
    lo_x, hi_x = max(-s[0] for s in shifts.values()), min(W - s[0] for s in shifts.values())
    lo_y, hi_y = max(-s[1] for s in shifts.values()), min(H - s[1] for s in shifts.values())
    if hi_x - lo_x < 16 or hi_y - lo_y < 16:
        return None
    sx, w = _place(cx, need_x, lo_x, hi_x)
    sy, h = _place(cy, need_y, lo_y, hi_y)
    w, h = int(math.floor(w)), int(math.floor(h))
    ccx, ccy = sx + w / 2, sy + h / 2  # crop centre (= box centre unless the box is near an edge)

    def axis(center, size, offs, full, step):
        exact = {pid: center + o - size / 2 for pid, o in offs.items()}
        if not step:
            org = {pid: min(max(0, int(round(v))), full - size) for pid, v in exact.items()}
            return org, size
        best = None
        for t in range(-(step // 2), step // 2 + 1):
            org = {pid: int(round((v + t) / step)) * step for pid, v in exact.items()}
            org = {pid: min(max(0, x), ((full - 16) // step) * step) for pid, x in org.items()}
            res = [o - org[pid] for pid, o in offs.items()]
            spread = max(res) - min(res)
            sz = min(min(size, full - x) for x in org.values())
            key = (spread, -sz, abs(t))
            if best is None or key < best[0]:
                best = (key, org, sz)
        return best[1], best[2]

    mx, my = mcu if mcu else (None, None)
    ox, w = axis(ccx, w, {k: s[0] for k, s in shifts.items()}, W, mx)
    oy, h = axis(ccy, h, {k: s[1] for k, s in shifts.items()}, H, my)
    origins = {pid: (ox[pid], oy[pid]) for pid in shifts}
    # reference rectangle = what the reference position's crop shows
    inv0 = pos0.inverse()
    r0 = cv2.transform(np.array([[origins[pos0.pid]]], np.float64), inv0)[0, 0]
    ref_rect = (float(r0[0]), float(r0[1]), w, h)
    err = {p.pid: _edge_error(p, ref_rect, origins[p.pid]) for p in positions}
    rx, ry = ref_rect[0], ref_rect[1]
    margins = (int(bx0 - rx), int(by0 - ry), int(rx + w - bx1), int(ry + h - by1))
    slack = (max(mcu) // 2) if mcu else 0  # JPEG blocks may push the box off-centre a little
    off = (rx + w / 2 - cx, ry + h / 2 - cy)
    return CropPlan("crop", w, h, (rx, ry), origins, {}, err, margins,
                    min(margins) >= margin - slack, bool(mcu), off)


# --------------------------------------------------------------------------
# Output size estimates
# --------------------------------------------------------------------------
def estimates(photos: list[Photo], w: int, h: int, ratio: float | None, hq_ratio: float | None = None) -> dict:
    area = w * h
    raw = sum(area * 3 + 64 * 1024 for _ in photos)
    jpeg = sum(int(p.size_bytes * area / (p.width * p.height)) for p in photos)
    return {"tiff": raw, "tiff_deflate": int(raw * ratio) if ratio else None, "jpeg": jpeg,
            "jpeg_hq": int(raw * hq_ratio) if hq_ratio else None}


# Measured throughput gain of the parallel export over one photo at a time (4 cores).
# Pillow holds the GIL while deflating, so TIFF Deflate barely gains.
# Resampling (cv2) releases the GIL, so a plain TIFF with resampling gains more.
PARALLEL_GAIN = {("crop", "tiff"): 1.8, ("crop", "tiff_deflate"): 1.05, ("crop", "jpeg"): 1.7,
                 ("resample", "tiff"): 2.8, ("resample", "tiff_deflate"): 1.05,
                 ("crop", "jpeg_hq"): 2.4, ("resample", "jpeg_hq"): 1.7}


def benchmark(photos: list[Photo], plan: CropPlan, jpegtran: str | None, cancelled=lambda: False) -> dict:
    """Export one real photo in every available format to a temp folder.

    Returns {fmt: (seconds, bytes)} for that one photo. In resample mode a photo
    that is actually warped is used, so the timing includes the resampling.
    """
    import tempfile
    import time
    ph = next((p for p in photos if p.pos in plan.warp), photos[0])
    fmts = [f for f in FORMATS if not (f == "jpeg" and (plan.mode == "resample" or not ph.is_jpeg))]
    out = {}
    with tempfile.TemporaryDirectory(prefix="photoalign-bench-") as d:
        for f in fmts:
            if cancelled():
                break
            sub = Path(d) / f
            sub.mkdir()
            t = time.perf_counter()
            dst = export_one(ph, plan, f, sub, jpegtran)
            out[f] = (time.perf_counter() - t, dst.stat().st_size)
    return out


def total_seconds(per_photo: float, fmt: str, mode: str, n: int) -> float:
    gain = min(PARALLEL_GAIN.get((mode, fmt), 1.0), WORKERS, max(1, n))
    return per_photo * n / gain


def human_time(sec: float) -> str:
    if sec < 60:
        return f"±{max(1, round(sec))} detik"
    m = round(sec / 60)
    if m < 60:
        return f"±{m} menit"
    return f"±{m // 60} jam {m % 60} menit"


def human(n) -> str:
    if n is None:
        return "menghitung…"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
FORMATS = {
    "tiff": ("TIFF tanpa kompresi", ".tif"),
    "tiff_deflate": ("TIFF Deflate (dikompres lossless)", ".tif"),
    "jpeg": ("JPEG lossless (tanpa encode ulang)", ".jpg"),
    "jpeg_hq": ("JPEG kualitas tinggi (encode ulang, tidak lossless)", ".jpg"),
}
# Camera JPEGs are ~quality 99. 98 with the source's own chroma subsampling stays
# within ~0.6 grey levels on average (max ~7) at a size slightly below the original.
JPEG_HQ_QUALITY = 98


def _subsampling(mcu) -> int:
    """Pillow subsampling code matching the source JPEG: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0."""
    return {(16, 8): 1, (16, 16): 2}.get(tuple(mcu) if mcu else None, 0)


def find_jpegtran() -> str | None:
    exe = "jpegtran.exe" if sys.platform == "win32" else "jpegtran"
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    for cand in (base / "bin" / exe, Path(sys.executable).parent / exe):
        if cand.is_file():
            return str(cand)
    return shutil.which("jpegtran")


def out_name(path: Path, ext: str) -> str:
    stem = path.name
    while Path(stem).suffix.lower() in IMG_EXTS:
        stem = Path(stem).stem
    return stem + ext


def export_one(photo: Photo, plan: CropPlan, fmt: str, out_dir: Path, jpegtran: str | None) -> Path:
    pid = photo.pos
    if fmt == "jpeg" and photo.is_jpeg and pid in plan.origins:
        dst = out_dir / out_name(photo.path, ".jpg")
        x, y = plan.origins[pid]
        _crop_jpeg_lossless(photo.path, dst, (x, y, plan.w, plan.h), jpegtran)
        return dst
    if fmt == "jpeg_hq":
        dst = out_dir / out_name(photo.path, ".jpg")
        _write_jpeg_hq(photo.path, dst, plan, pid, _subsampling(photo.mcu if photo.is_jpeg else None))
        return dst
    dst = out_dir / out_name(photo.path, ".tif")
    compression = "tiff_adobe_deflate" if fmt == "tiff_deflate" else None
    _write_tiff(photo.path, dst, plan, pid, compression)
    return dst


def _write_tiff(src: Path, dst: Path, plan: CropPlan, pid: int, compression):
    w, h = plan.w, plan.h
    with Image.open(src) as im:
        exif = im.info.get("exif")
        icc = im.info.get("icc_profile")
        if im.mode in ("RGB", "L", "RGBA", "CMYK"):
            if pid in plan.origins:
                x, y = plan.origins[pid]
                out = im.crop((x, y, x + w, y + h))
            else:
                arr = np.asarray(im)
                out = Image.fromarray(_warp(arr, plan.warp[pid], w, h))
            kw = {}
            if compression:
                kw["compression"] = compression
            if icc:
                kw["icc_profile"] = icc
            tags = _tiff_tags(im) if exif else None
            if tags:
                kw["tiffinfo"] = tags
            out.save(dst, format="TIFF", **kw)
            return
    # high bit-depth TIFF/PNG input: go through OpenCV to keep 16 bit
    arr = imread(src, cv2.IMREAD_UNCHANGED)
    if pid in plan.origins:
        x, y = plan.origins[pid]
        out = arr[y:y + h, x:x + w]
    else:
        out = _warp(arr, plan.warp[pid], w, h)
    params = [cv2.IMWRITE_TIFF_COMPRESSION, 8 if compression else 1]
    ok, buf = cv2.imencode(".tif", out, params)
    if not ok:
        raise IOError(f"Gagal menulis {dst}")
    buf.tofile(str(dst))


def _write_jpeg_hq(src: Path, dst: Path, plan: CropPlan, pid: int, subsampling: int):
    """Crop/resample, then encode a new JPEG. Not lossless, but keeps the full EXIF."""
    w, h = plan.w, plan.h
    with Image.open(src) as im:
        exif = im.info.get("exif")
        icc = im.info.get("icc_profile")
        if im.mode in ("RGB", "L", "CMYK", "RGBA"):
            if pid in plan.origins:
                x, y = plan.origins[pid]
                out = im.crop((x, y, x + w, y + h))
            else:
                out = Image.fromarray(_warp(np.asarray(im), plan.warp[pid], w, h))
            if out.mode == "RGBA":
                out = out.convert("RGB")
        else:  # high bit-depth input: OpenCV keeps 16 bit, JPEG needs 8
            arr = imread(src, cv2.IMREAD_UNCHANGED)
            if pid in plan.origins:
                x, y = plan.origins[pid]
                arr = arr[y:y + h, x:x + w]
            else:
                arr = _warp(arr, plan.warp[pid], w, h)
            if arr.dtype != np.uint8:
                arr = (arr / 257.0 + 0.5).clip(0, 255).astype(np.uint8)
            if arr.ndim == 3:
                arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)
            out = Image.fromarray(arr)
    kw = {"quality": JPEG_HQ_QUALITY, "subsampling": subsampling, "optimize": True}
    if exif:
        kw["exif"] = exif
    if icc:
        kw["icc_profile"] = icc
    out.save(dst, format="JPEG", **kw)


_IFD0_KEEP = (270, 271, 272, 274, 305, 306, 315, 33432)  # desc, make, model, orientation, software, datetime, artist, copyright


def _tiff_tags(im) -> dict:
    """Basic camera metadata for TIFF output. The full EXIF block (with its
    sub-IFDs) cannot be written by libtiff, so the essentials go into IFD0."""
    try:
        ex = im.getexif()
    except Exception:
        return {}
    tags = {k: ex[k] for k in _IFD0_KEEP if k in ex}
    sub = ex.get_ifd(0x8769)
    if 36867 in sub:  # DateTimeOriginal -> DateTime, so sorting by date still works
        tags[306] = sub[36867]
    desc = []
    for k, label in ((33434, "Exposure"), (33437, "F"), (34855, "ISO"), (37386, "Focal")):
        if k in sub:
            desc.append(f"{label}={sub[k]}")
    if desc and 270 not in tags:
        tags[270] = "; ".join(desc)
    out = {}
    for k, v in tags.items():
        if isinstance(v, bytes):
            v = v.decode("latin-1", "replace")
        if isinstance(v, str):
            v = v.replace("\x00", "").strip()
            if not v:
                continue
        out[k] = v
    return out


def _warp(arr: np.ndarray, T: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.warpAffine(arr, T, (w, h), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def _strip_mpf(path: Path):
    """Remove the MPF (multi-picture) APP2 segment: after cropping, the embedded
    preview images it points to no longer exist in the file."""
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        return
    out = bytearray(data[:2])
    i = 2
    changed = False
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xDA:  # start of scan: copy the rest unchanged
            break
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        seg = data[i:i + 2 + seg_len]
        if marker == 0xE2 and seg[4:8] == b"MPF\x00":
            changed = True
        else:
            out += seg
        i += 2 + seg_len
    if changed:
        out += data[i:]
        path.write_bytes(bytes(out))


def _crop_jpeg_lossless(src: Path, dst: Path, box, jpegtran: str | None):
    _crop_jpeg_raw(src, dst, box, jpegtran)
    _strip_mpf(dst)


def _crop_jpeg_raw(src: Path, dst: Path, box, jpegtran: str | None):
    x, y, w, h = box
    if jpegtran:
        r = subprocess.run([jpegtran, "-copy", "all", "-crop", f"{w}x{h}+{x}+{y}",
                            "-outfile", str(dst), str(src)],
                           capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode(errors="replace").strip() or "jpegtran gagal")
        return
    _crop_jpeg_dct(src, dst, box)


def _crop_jpeg_dct(src: Path, dst: Path, box):
    """Lossless crop on DCT coefficients (used when jpegtran is not available)."""
    import jpeglib
    x, y, w, h = box
    d = jpeglib.read_dct(str(src))
    sf = np.asarray(d.samp_factor)  # rows: [v, h] per component
    vmax, hmax = int(sf[:, 0].max()), int(sf[:, 1].max())
    mw, mh = 8 * hmax, 8 * vmax
    if x % mw or y % mh:
        raise ValueError("Posisi crop tidak sejajar blok JPEG")
    mx, my = x // mw, y // mh
    nx, ny = math.ceil(w / mw), math.ceil(h / mh)
    comps = [d.Y, d.Cb, d.Cr] if d.has_chrominance else [d.Y]
    out = []
    for c, arr in enumerate(comps):
        v, hh = int(sf[c, 0]), int(sf[c, 1])
        out.append(np.ascontiguousarray(arr[my * v:(my + ny) * v, mx * hh:(mx + nx) * hh]))
    d.Y = out[0]
    if len(out) == 3:
        d.Cb, d.Cr = out[1], out[2]
    d.height, d.width = h, w
    d.write_dct(str(dst))


def write_log(path: Path, photos: list[Photo], positions: list[Position], plan: CropPlan, fmt: str):
    import csv
    pos = {p.pid: p for p in positions}
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "time", "position", "method", "crop_x", "crop_y", "crop_w", "crop_h",
                     "scale", "rotation_deg", "M_ref_to_photo", "edge_error_px", "format"])
        for ph in photos:
            p = pos[ph.pos]
            if ph.pos in plan.origins:
                method = "crop"
                x, y = plan.origins[ph.pos]
            else:
                method = "resample (Lanczos4)"
                x, y = plan.ref_origin
            wr.writerow([ph.name, ph.time.isoformat(sep=" "), p.label, method, x, y, plan.w, plan.h,
                         f"{p.scale:.6f}", f"{p.angle:.5f}",
                         " ".join(f"{v:.6f}" for v in p.M.ravel()),
                         f"{plan.edge_err.get(ph.pos, 0):.1f}", fmt])
