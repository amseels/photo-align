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
FINE_FLAG = cv2.IMREAD_REDUCED_GRAYSCALE_2     # measuring each position (precise)
FINE_SCALE = 2
# The experiment panel moves and deforms during the test, so alignment uses only
# the background. Excluded: the panel plus this margin (fraction of the photo width,
# covers tilt), and everything above it within its columns (the loading beam).
PANEL_PAD = 0.03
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
    panel: tuple[int, int, int, int] | None = None  # experiment panel in this photo (full-res px)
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
    # Full camera change incl. perspective (3x3, reference -> this position), used when
    # resampling. M (shift/scale/rotation) is kept for grouping and the plain crop.
    Hm: np.ndarray | None = None
    # Change in lens distortion vs. the reference (radial, about the image centre):
    # (cx, cy, R, k) with q' = q + k * R * r * |r|^2, r = (q - c) / R. k * R is the
    # extra displacement at the image corner, in px. None = no lens term.
    dist: tuple[float, float, float, float] | None = None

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

    @property
    def H3(self) -> np.ndarray:
        """3x3 reference -> this position, with perspective when it was measured."""
        if self.Hm is not None:
            return self.Hm
        return np.vstack([self.M, [0.0, 0.0, 1.0]])

    @property
    def lens_px(self) -> float:
        """Extra lens displacement at the image corner (px); 0 if none."""
        return 0.0 if self.dist is None else self.dist[2] * self.dist[3]

    def apply_full(self, pts) -> np.ndarray:
        """Reference-frame points -> where they are in this position's photo."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return radial(cv2.perspectiveTransform(pts, self.H3).reshape(-1, 2), self.dist)

    def inverse_full(self, pts) -> np.ndarray:
        """Points in this position's photo -> reference frame."""
        q = radial_inverse(np.asarray(pts, dtype=np.float64).reshape(-1, 2), self.dist)
        return cv2.perspectiveTransform(q.reshape(-1, 1, 2), np.linalg.inv(self.H3)).reshape(-1, 2)


def radial(q: np.ndarray, dist) -> np.ndarray:
    """Apply the radial lens term (see Position.dist) to points q (N x 2)."""
    if dist is None or dist[3] == 0:
        return q
    cx, cy, R, k = dist
    r = (q - (cx, cy)) / R
    return q + k * R * r * (r * r).sum(1, keepdims=True)


def radial_inverse(q: np.ndarray, dist, iters: int = 6) -> np.ndarray:
    if dist is None or dist[3] == 0:
        return q
    cx, cy, R, k = dist
    p = q.copy()
    for _ in range(iters):  # fixed point: the term is tiny, converges fast
        r = (p - (cx, cy)) / R
        p = q - k * R * r * (r * r).sum(1, keepdims=True)
    return p

IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def imread(path: Path, flags: int) -> np.ndarray:
    """cv2.imread that also works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"Cannot read {path}")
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


def phase_shift(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float, float]:
    """(dx, dy, response): content at p in `a` is at p + (dx, dy) in `b`.

    `mask` (uint8, 255 = use) limits the comparison to the background; its edges
    are feathered so they do not correlate with themselves.
    """
    key = (a.shape[1], a.shape[0])
    if key not in _win:
        _win[key] = cv2.createHanningWindow(key, cv2.CV_32F)
    fa, fb = _prep(a), _prep(b)
    if mask is not None:
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3)
        fa, fb = fa * m, fb * m
    (dx, dy), r = cv2.phaseCorrelate(fa, fb, _win[key])
    return float(dx), float(dy), float(r)


_sift = None


def features(img: np.ndarray, mask: np.ndarray | None = None):
    """SIFT keypoints + descriptors, only where mask is set.

    No keypoint cap: OpenCV keeps the N strongest *before* applying the mask, and
    the speckle panel would take them all.
    """
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=0)
    return _sift.detectAndCompute(img, mask)


def bg_mask(shape, scale: float, panels, width: int) -> np.ndarray:
    """uint8 mask (255 = background) for an image of `shape` at 1/scale resolution.

    Each panel rect (full-res px) is excluded with a margin, together with
    everything above it in its columns (the loading beam moves with the panel).
    """
    m = np.full(shape[:2], 255, np.uint8)
    pad = PANEL_PAD * width
    for r in panels:
        if r is None:
            continue
        x0, y0, x1, y1 = r
        m[: max(0, int((y1 + pad) / scale)), max(0, int((x0 - pad) / scale)): max(0, int((x1 + pad) / scale))] = 0
    return m


def _match(fa, fb, scale: float):
    """Ratio-test matches as full-res point pairs (a -> b), or None."""
    ka, da = fa
    kb, db = fb
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return None
    pa = (np.float32([ka[m.queryIdx].pt for m in good]) + 0.5) * scale - 0.5
    pb = (np.float32([kb[m.trainIdx].pt for m in good]) + 0.5) * scale - 0.5
    return pa, pb


def similarity(fa, fb, scale: float) -> tuple[np.ndarray | None, int]:
    """Similarity transform (full-res px) mapping image a -> image b."""
    M, _, _, n = measure(fa, fb, scale, perspective=False)
    return M, n


def measure(fa, fb, scale: float, perspective: bool = True, size: tuple[int, int] | None = None):
    """(M, Hm, dist, inliers): similarity, and optionally perspective + lens change, a -> b.

    Hm is None when perspective was not asked for or could not be trusted; dist
    (see Position.dist) is None without `size` or when the lens term is not trusted.
    """
    pm = _match(fa, fb, scale)
    if pm is None:
        return None, None, None, 0
    pa, pb = pm
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                         ransacReprojThreshold=1.5 * scale,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return None, None, None, 0
    n_in = int(inl.sum())
    if n_in < 12:
        return None, None, None, n_in
    sel = inl.ravel().astype(bool)
    M = _balanced_similarity(pa[sel].astype(np.float64), pb[sel].astype(np.float64))
    Hm, dist = (None, None)
    if perspective:
        Hm, dist = _homography(pa, pb, scale, M, size)
    return M, Hm, dist, n_in


# Largest believable change of lens distortion, as displacement at the corner
# relative to the half-diagonal. Measured changes on real data were ~2-3 px.
MAX_LENS = 0.004


def _homography(pa, pb, scale: float, M: np.ndarray, size=None):
    """(Hm, dist): perspective transform a -> b plus a radial lens change,
    balanced over the photo like the similarity.

    Hm is None when there are too few points or it strays far from the
    similarity, which would mean the points do not pin the perspective down.
    The lens term is fitted together with Hm when the photo size is known; it
    is dropped when it comes out implausibly large.
    """
    # Pick the points with the (stiff) similarity model, with a loose threshold that
    # still admits the perspective residual. A RANSAC homography is flexible enough
    # to fit one part of the background and discard another side as "outliers".
    _, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                         ransacReprojThreshold=3.0 * scale,
                                         maxIters=10000, confidence=0.999)
    if inl is None or inl.sum() < 30:
        return None, None
    sel = inl.ravel().astype(bool)
    A, B = pa[sel].astype(np.float64), pb[sel].astype(np.float64)
    Hm = _refine_homography(A, B, np.vstack([M, [0.0, 0.0, 1.0]]))
    lo, hi = A.min(0), A.max(0)
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]]])
    ph = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    pm = corners @ M[:, :2].T + M[:, 2]
    if np.max(np.hypot(*(ph - pm).T)) > 0.02 * max(hi - lo):
        return None, None
    dist = None
    if size is not None:
        W, H = size
        H2, k = _refine_with_lens(A, B, Hm, (W / 2.0, H / 2.0, math.hypot(W, H) / 2.0))
        if abs(k) <= MAX_LENS:
            Hm, dist = H2, (W / 2.0, H / 2.0, math.hypot(W, H) / 2.0, float(k))
    return Hm, dist


def _refine_with_lens(pa, pb, H0, centre, iters: int = 25):
    """Jointly fit homography + radial lens term (Gauss-Newton, balanced weights)."""
    cx, cy, R = centre
    w = np.sqrt(_cell_weights(pa))[:, None]

    def model(p):
        Hm = np.append(p[:8], 1.0).reshape(3, 3)
        q = cv2.perspectiveTransform(pa.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        return radial(q, (cx, cy, R, p[8]))

    p = np.r_[(H0 / H0[2, 2]).ravel()[:8], 0.0]
    steps = np.array([1e-6, 1e-6, 1e-3, 1e-6, 1e-6, 1e-3, 1e-11, 1e-11, 1e-7])
    for _ in range(iters):
        r = ((model(p) - pb) * w).ravel()
        J = np.empty((len(r), 9))
        for k in range(9):
            d = np.zeros(9)
            d[k] = steps[k]
            J[:, k] = (((model(p + d) - pb) * w).ravel() - r) / steps[k]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        p = p + step
        if np.all(np.abs(step) < steps * 1e-3):
            break
    return np.append(p[:8], 1.0).reshape(3, 3), p[8]


def _cell_weights(pa: np.ndarray, grid: int = 4) -> np.ndarray:
    lo, hi = pa.min(0), pa.max(0)
    cell = np.floor((pa - lo) / np.maximum(hi - lo, 1e-6) * grid).clip(0, grid - 1).astype(int)
    key = cell[:, 0] * grid + cell[:, 1]
    counts = np.bincount(key, minlength=grid * grid)
    return 1.0 / counts[key]


def _refine_homography(pa: np.ndarray, pb: np.ndarray, H0: np.ndarray, iters: int = 15) -> np.ndarray:
    """Gauss-Newton on the reprojection error, every photo area weighted equally."""
    w = np.sqrt(_cell_weights(pa))
    # normalise coordinates for a well-conditioned problem
    ca, sa = pa.mean(0), pa.std() or 1.0
    cb, sb = pb.mean(0), pb.std() or 1.0
    Ta = np.array([[1 / sa, 0, -ca[0] / sa], [0, 1 / sa, -ca[1] / sa], [0, 0, 1]])
    Tb = np.array([[1 / sb, 0, -cb[0] / sb], [0, 1 / sb, -cb[1] / sb], [0, 0, 1]])
    a = (pa - ca) / sa
    b = (pb - cb) / sb
    Hn = Tb @ H0 @ np.linalg.inv(Ta)
    h = (Hn / Hn[2, 2]).ravel()[:8]

    def resid(h):
        H = np.append(h, 1.0).reshape(3, 3)
        q = np.c_[a, np.ones(len(a))] @ H.T
        r = q[:, :2] / q[:, 2:3] - b
        return (r * w[:, None]).ravel()

    for _ in range(iters):
        r = resid(h)
        J = np.empty((len(r), 8))
        for k in range(8):
            d = np.zeros(8)
            d[k] = 1e-7
            J[:, k] = (resid(h + d) - r) / 1e-7
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        h = h + step
        if np.max(np.abs(step)) < 1e-10:
            break
    Hn = np.append(h, 1.0).reshape(3, 3)
    H = np.linalg.inv(Tb) @ Hn @ Ta
    return H / H[2, 2]


def _balanced_similarity(pa: np.ndarray, pb: np.ndarray, grid: int = 4) -> np.ndarray:
    """Least-squares similarity where every area of the photo counts equally.

    Background detail is uneven (e.g. a sign full of features in one corner);
    an unweighted fit would align that corner and leave the rest off. Matches
    are binned in a grid x grid layout and each occupied cell gets equal weight.
    """
    w = np.sqrt(_cell_weights(pa, grid))
    n = len(pa)
    X = np.zeros((2 * n, 4))
    X[0::2] = np.c_[pa[:, 0], -pa[:, 1], np.ones(n), np.zeros(n)]
    X[1::2] = np.c_[pa[:, 1], pa[:, 0], np.zeros(n), np.ones(n)]
    ww = np.repeat(w, 2)
    a, b, tx, ty = np.linalg.lstsq(X * ww[:, None], pb.ravel() * ww, rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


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

    Only the background is compared: the experiment panel (found in every photo)
    moves and deforms during the test and is masked out.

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

    report(0, "Reading metadata…")
    with ThreadPoolExecutor(WORKERS) as ex:
        photos = list(ex.map(read_meta, paths))
    photos.sort(key=lambda p: (p.time, p.name))

    sizes = {(p.width, p.height) for p in photos}
    if len(sizes) > 1:
        common = max(sizes, key=lambda s: sum((p.width, p.height) == s for p in photos))
        odd = [p for p in photos if (p.width, p.height) != common]
        warnings.append(f"{len(odd)} photos have a different resolution and were skipped: "
                        + ", ".join(p.name for p in odd[:5]) + ("…" if len(odd) > 5 else ""))
        photos = [p for p in photos if (p.width, p.height) == common]
    if not photos:
        return [], [], warnings + ["No photos could be processed."]

    W, H = photos[0].width, photos[0].height
    n = len(photos)
    for i in range(1, n):
        photos[i].gap_s = (photos[i].time - photos[i - 1].time).total_seconds()

    # 1) coarse pass: find the panel in every photo, compare backgrounds of neighbours
    prev = None
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, img in enumerate(ex.map(lambda p: imread(p.path, COARSE_FLAG), photos)):
            s = W / img.shape[1]
            photos[i].thumb = _tiny(img)
            photos[i].panel = panel_rect(img, s)
            if prev is not None:
                mask = bg_mask(img.shape, s, (photos[i - 1].panel, photos[i].panel), W)
                dx, dy, r = phase_shift(prev, img, mask)
                photos[i].shift_prev = (dx * s, dy * s)
                photos[i].response_prev = r
            prev = img
            report(0.02 + 0.63 * (i + 1) / n, f"Comparing photo {i + 1}/{n}")
    del prev
    no_panel = [p for p in photos if p.panel is None]
    if no_panel:
        warnings.append(f"The experiment panel was not found in {len(no_panel)} photos "
                        f"(e.g. {no_panel[0].name}); those photos are aligned using their whole content.")

    # 2) verify suspicious pairs with features
    gap_s = st.gap_min * 60
    suspects = [i for i in range(1, n)
                if (photos[i].gap_s or 0) >= gap_s
                or math.hypot(*photos[i].shift_prev) > st.tol_px / 2
                or (photos[i].response_prev or 0) < 0.5]
    feat_cache: dict[int, tuple] = {}

    def feat(i):
        if i not in feat_cache:
            img = imread(photos[i].path, FEAT_FLAG)
            feat_cache[i] = features(img, bg_mask(img.shape, W / img.shape[1], (photos[i].panel,), W))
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
        report(0.65 + 0.15 * (k + 1) / max(1, len(suspects)), f"Checking change {k + 1}/{len(suspects)}")

    # 3) transform of each run vs. the first photo, then merge runs
    #    (at 1/2 resolution, background only, for precision)
    starts = [0] + sorted(changes)
    feat_cache.clear()
    ref_feat = fine_features(photos[0])
    run_M, run_H, run_D, run_inl = [], [], [], []
    for k, s in enumerate(starts):
        if k == 0:
            run_M.append(IDENTITY.copy()); run_H.append(np.eye(3)); run_D.append(None); run_inl.append(0)
        else:
            M, Hm, dist, n_in = measure(ref_feat, fine_features(photos[s]), FINE_SCALE, size=(W, H))
            if M is None:
                warnings.append(f"Could not match {photos[s].name} with the first photo; "
                                "it is treated as the same position. Check it with the overlay.")
                M = IDENTITY.copy()
            run_M.append(M); run_H.append(Hm); run_D.append(dist); run_inl.append(n_in)
        report(0.80 + 0.20 * (k + 1) / len(starts), f"Aligning position {k + 1}/{len(starts)}")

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
        hs = [run_H[k] / run_H[k][2, 2] for k in c if run_H[k] is not None]
        Hm = np.eye(3) if pid == 0 else (np.mean(hs, axis=0) if hs else None)
        ds = [run_D[k] for k in c if run_D[k] is not None]
        dist = None
        if pid != 0 and ds and hs:
            dist = ds[0][:3] + (float(np.mean([d[3] for d in ds])),)
        positions.append(Position(pid=pid, M=M, inliers=max(run_inl[k] for k in c), Hm=Hm, dist=dist))
        for k in c:
            for i in range(bounds[k], bounds[k + 1]):
                photos[i].pos = pid
    relabel(positions)
    return photos, positions, warnings


def relabel(positions: list[Position]):
    for i, p in enumerate(positions):
        p.label = "Position " + (chr(ord("A") + i) if i < 26 else str(i + 1))


def detect_panel(photo: Photo) -> tuple[int, int, int, int] | None:
    img = imread(photo.path, COARSE_FLAG)
    return panel_rect(img, photo.width / img.shape[1])


def panel_rect(img: np.ndarray, s: float) -> tuple[int, int, int, int] | None:
    """Find the bright, finely textured experiment panel (e.g. speckle pattern).

    `img` is a reduced greyscale photo, `s` its downscale factor. Returns the
    panel's bounding box in full-res image coordinates, or None.
    """
    img = img.astype(np.float32)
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


def fine_features(photo: Photo):
    """Background SIFT features at 1/2 resolution (panel masked out)."""
    img = imread(photo.path, FINE_FLAG)
    panel = photo.panel if photo.panel is not None else panel_rect(
        cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA),
        photo.width / (img.shape[1] // 4))
    return features(img, bg_mask(img.shape, photo.width / img.shape[1], (panel,), photo.width))


def align_photo(ref: Photo, photo: Photo) -> np.ndarray | None:
    M, _ = similarity(fine_features(ref), fine_features(photo), FINE_SCALE)
    return M


def panel_area(photos: list[Photo], positions: list[Position], W: int, H: int):
    """Everything the panel covers in any photo, in reference-frame coordinates.

    The crop is centred on this, so the panel stays fully in view however it
    moves or tilts during the test. Returns None if no panel was found.
    """
    pos = {p.pid: p for p in positions}
    pts = []
    for ph in photos:
        if ph.panel is None or ph.pos not in pos:
            continue
        x0, y0, x1, y1 = ph.panel
        c = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], np.float64)
        pts.append(pos[ph.pos].inverse_full(c))
    if not pts:
        return None
    pts = np.vstack(pts)
    ox0, oy0, ox1, oy1 = overlap_box(positions, W, H)
    x0, y0 = max(pts[:, 0].min(), ox0), max(pts[:, 1].min(), oy0)
    x1, y1 = min(pts[:, 0].max(), ox1), min(pts[:, 1].max(), oy1)
    if x1 - x0 < 50 or y1 - y0 < 50:
        return None
    return (float(x0), float(y0), float(x1), float(y1))


# --------------------------------------------------------------------------
# Quality check at camera changes
# --------------------------------------------------------------------------
@dataclass
class ChangeCheck:
    """How much fake strain a DIC would see across one camera change after correction.

    Measured on the panel between the last photo before and the first photo
    after the change. Any real change of the panel during the pause is included,
    so these are upper bounds.
    """
    before: str
    after: str
    from_label: str
    to_label: str
    uniform: float      # mean strain over the panel (fraction, e.g. 0.0003 = 0.03 %)
    low: float          # 5th percentile of the minor principal strain
    high: float         # 95th percentile of the major principal strain
    control: bool = False  # True: two photos without a camera change (noise level)

    @property
    def worst(self) -> float:
        return max(abs(self.low), abs(self.high))


def _panel_strain(A: np.ndarray, B: np.ndarray, roi, predict, P: int = 256, step: int = 192):
    """Mini DIC: patch displacements of B vs A on the panel, minus `predict` (A px -> B px).

    Returns (uniform, low, high) strain of what is left, or None.
    """
    x0, y0, x1, y1 = roi
    win = cv2.createHanningWindow((P, P), cv2.CV_32F)
    xs = list(range(x0, x1 - P, step))
    ys = list(range(y0, y1 - P, step))
    if len(xs) < 4 or len(ys) < 4:
        return None
    U = np.zeros((len(ys), len(xs)))
    V = np.zeros_like(U)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            c = np.array([[x + P / 2, y + P / 2]])
            q = predict(c)[0]
            bx, by = int(round(q[0] - P / 2)), int(round(q[1] - P / 2))
            if bx < 0 or by < 0 or bx + P > B.shape[1] or by + P > B.shape[0]:
                return None
            a = A[y:y + P, x:x + P]
            b = B[by:by + P, bx:bx + P]
            (dx, dy), _ = cv2.phaseCorrelate(a - a.mean(), b - b.mean(), win)
            # measured position in B minus predicted position = what correction leaves
            U[j, i] = bx + P / 2 + dx - q[0]
            V[j, i] = by + P / 2 + dy - q[1]
    exx = np.gradient(U, step, axis=1)
    eyy = np.gradient(V, step, axis=0)
    exy = 0.5 * (np.gradient(U, step, axis=0) + np.gradient(V, step, axis=1))
    c = (exx + eyy) / 2
    r = np.sqrt(((exx - eyy) / 2) ** 2 + exy ** 2)
    e2 = cv2.GaussianBlur((c - r).astype(np.float32), (0, 0), 1)
    e1 = cv2.GaussianBlur((c + r).astype(np.float32), (0, 0), 1)
    return float(np.median(c)), float(np.percentile(e2, 5)), float(np.percentile(e1, 95))


def check_changes(photos: list[Photo], positions: list[Position], progress=None,
                  cancelled=lambda: False) -> list[ChangeCheck]:
    """ChangeCheck for every camera change, plus one control pair without a change."""
    pos = {p.pid: p for p in positions}
    pairs = [(i, False) for i in range(1, len(photos)) if photos[i].pos != photos[i - 1].pos]
    ctrl = next((i for i in range(1, len(photos)) if photos[i].pos == photos[i - 1].pos), None)
    if ctrl is not None:
        pairs.insert(0, (ctrl, True))
    out = []
    for k, (i, is_ctrl) in enumerate(pairs):
        if cancelled():
            raise Cancelled()
        if progress:
            progress(k / max(1, len(pairs)), f"Checking camera change {k + 1}/{len(pairs)}")
        a, b = photos[i - 1], photos[i]
        if a.panel is None or a.pos not in pos or b.pos not in pos:
            continue
        pa, pb = pos[a.pos], pos[b.pos]
        A = imread(a.path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        B = imread(b.path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        x0, y0, x1, y1 = a.panel
        m = 150
        res = _panel_strain(A, B, (x0 + m, y0 + m, x1 - m, y1 - m),
                            lambda c: pb.apply_full(pa.inverse_full(c)))
        if res is None:
            continue
        out.append(ChangeCheck(a.name, b.name, pa.label, pb.label, *res, control=is_ctrl))
    return out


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
    warp: dict[int, object]                     # pid -> 3x3 map output px -> source px, or (3x3, lens dist)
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
        corners = p.inverse_full([[0, 0], [W, 0], [0, H], [W, H]])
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
    true = p.apply_full(us + [rx, ry])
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
                q = p.apply_full(rect)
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
        ref_plain = _is_int_shift(pos0.H3[:2]) and np.allclose(pos0.H3[2], [0, 0, 1])
        rx = min(max(rx, 0), W - w) if ref_plain else rx
        ry = min(max(ry, 0), H - h) if ref_plain else ry
        origins, warp, err = {}, {}, {}
        for p in positions:
            T = p.H3 @ np.array([[1.0, 0, rx], [0, 1.0, ry], [0, 0, 1]])  # output px -> source px
            T = T / T[2, 2]
            if p.lens_px == 0 and np.allclose(T[2], [0, 0, 1], atol=1e-12) and _is_int_shift(T[:2]):
                ox, oy = int(round(T[0, 2])), int(round(T[1, 2]))
                if 0 <= ox <= W - w and 0 <= oy <= H - h:
                    origins[p.pid] = (ox, oy)
                    err[p.pid] = 0.0
                    continue
            warp[p.pid] = (T, p.dist) if p.lens_px else T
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
        return f"±{max(1, round(sec))} s"
    m = round(sec / 60)
    if m < 60:
        return f"±{m} min"
    return f"±{m // 60} h {m % 60} min"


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
    "tiff": ("TIFF (uncompressed)", ".tif"),
    "tiff_deflate": ("TIFF Deflate (lossless compression)", ".tif"),
    "jpeg": ("Lossless JPEG (no re-encoding)", ".jpg"),
    "jpeg_hq": ("High-quality JPEG (re-encoded, not lossless)", ".jpg"),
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
        raise IOError(f"Could not write {dst}")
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


def warp_points(T, pts) -> np.ndarray:
    """Output (crop) px -> source photo px for one entry of CropPlan.warp."""
    T, dist = T if isinstance(T, tuple) else (T, None)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    if T.shape == (2, 3):
        T = np.vstack([T, [0.0, 0.0, 1.0]])
    return radial(cv2.perspectiveTransform(pts, T).reshape(-1, 2), dist)


def _warp(arr: np.ndarray, T, w: int, h: int) -> np.ndarray:
    if isinstance(T, tuple):  # perspective + lens: per-pixel map, built in strips to save memory
        out = np.empty((h, w) + arr.shape[2:], arr.dtype)
        xs = np.arange(w, dtype=np.float64)
        for y0 in range(0, h, 256):
            y1 = min(h, y0 + 256)
            gx, gy = np.meshgrid(xs, np.arange(y0, y1, dtype=np.float64))
            src = warp_points(T, np.c_[gx.ravel(), gy.ravel()])
            mx = src[:, 0].reshape(gx.shape).astype(np.float32)
            my = src[:, 1].reshape(gx.shape).astype(np.float32)
            out[y0:y1] = cv2.remap(arr, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        return out
    if T.shape == (3, 3):
        return cv2.warpPerspective(arr, T, (w, h), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT)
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
            raise RuntimeError(r.stderr.decode(errors="replace").strip() or "jpegtran failed")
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
        raise ValueError("Crop position is not aligned to the JPEG blocks")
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


def write_checks(path: Path, checks: list[ChangeCheck]):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["photo_before", "photo_after", "from", "to", "kind", "average_strain_pct",
                     "low_strain_pct_p5", "high_strain_pct_p95", "worst_strain_pct"])
        for c in checks:
            wr.writerow([c.before, c.after, c.from_label, c.to_label,
                         "no camera change (noise level)" if c.control else "camera change",
                         f"{c.uniform * 100:.4f}", f"{c.low * 100:.4f}", f"{c.high * 100:.4f}", f"{c.worst * 100:.4f}"])


def write_log(path: Path, photos: list[Photo], positions: list[Position], plan: CropPlan, fmt: str):
    import csv
    pos = {p.pid: p for p in positions}
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "time", "position", "method", "crop_x", "crop_y", "crop_w", "crop_h",
                     "scale", "rotation_deg", "M_ref_to_photo", "H_ref_to_photo", "lens_change_px_at_corner",
                     "edge_error_px", "format"])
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
                         " ".join(f"{v:.9g}" for v in p.H3.ravel()),
                         f"{p.lens_px:.3f}",
                         f"{plan.edge_err.get(ph.pos, 0):.1f}", fmt])
