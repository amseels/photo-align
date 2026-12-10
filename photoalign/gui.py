"""Qt user interface."""
from __future__ import annotations

import math
import shutil
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QCursor, QIcon, QImage, QKeySequence, QPainter,
                           QPainterPath, QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QDockWidget,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsObject,
                               QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsPolygonItem,
                               QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar,
                               QPushButton, QRadioButton, QToolBar, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from . import core
from .core import AnalysisSettings, CropPlan, Photo, Position

POS_COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2",
              "#edc948", "#ff9da7", "#9c755f", "#bab0ac"]


def pos_color(i: int) -> QColor:
    return QColor(POS_COLORS[i % len(POS_COLORS)])


def to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr)
    if arr.ndim == 2:
        h, w = arr.shape
        return QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    h, w, _ = arr.shape
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# --------------------------------------------------------------------------
# Background tasks
# --------------------------------------------------------------------------
class TaskSignals(QObject):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)


class Task(QRunnable):
    """Runs fn(progress, cancelled) in the thread pool."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = TaskSignals()
        self.cancel_event = threading.Event()

    def run(self):
        try:
            res = self.fn(lambda f, m: self.signals.progress.emit(f, m), self.cancel_event.is_set)
            self.signals.done.emit(res)
        except core.Cancelled:
            self.signals.failed.emit("Dibatalkan.")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.signals.failed.emit(f"{type(e).__name__}: {e}")


# --------------------------------------------------------------------------
# Editable box
# --------------------------------------------------------------------------
class BoxItem(QGraphicsObject):
    """Rectangle with resize handles; coordinates are scene (= full-res image) pixels."""
    changed = Signal(QRectF)    # while dragging
    committed = Signal(QRectF)  # mouse released

    HANDLE_PX = 7

    def __init__(self):
        super().__init__()
        self._rect = QRectF()
        self.resizable = True
        self.color = QColor("#ffcc00")
        self._drag = None
        self.setAcceptHoverEvents(True)
        self.setZValue(10)

    def rect(self) -> QRectF:
        return QRectF(self._rect)

    def setRect(self, r: QRectF):
        self.prepareGeometryChange()
        self._rect = QRectF(r).normalized()
        self.update()

    def _tol(self) -> float:
        views = self.scene().views() if self.scene() else []
        s = views[0].transform().m11() if views else 1.0
        return self.HANDLE_PX / max(s, 1e-6)

    def boundingRect(self) -> QRectF:
        t = self._tol() * 2
        return self._rect.adjusted(-t, -t, t, t)

    def paint(self, painter: QPainter, option, widget=None):
        pen = QPen(self.color, 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(self._rect)
        cx, cy = self._rect.center().x(), self._rect.center().y()
        t = self._tol()
        painter.drawLine(QPointF(cx - 2 * t, cy), QPointF(cx + 2 * t, cy))
        painter.drawLine(QPointF(cx, cy - 2 * t), QPointF(cx, cy + 2 * t))
        if self.resizable:
            painter.setBrush(QBrush(self.color))
            for p in self._handles().values():
                painter.drawRect(QRectF(p.x() - t / 2, p.y() - t / 2, t, t))

    def _handles(self):
        r = self._rect
        return {"tl": r.topLeft(), "tr": r.topRight(), "bl": r.bottomLeft(), "br": r.bottomRight(),
                "t": QPointF(r.center().x(), r.top()), "b": QPointF(r.center().x(), r.bottom()),
                "l": QPointF(r.left(), r.center().y()), "r": QPointF(r.right(), r.center().y())}

    def _hit(self, p: QPointF):
        t = self._tol() * 1.5
        if self.resizable:
            for name, h in self._handles().items():
                if abs(p.x() - h.x()) <= t and abs(p.y() - h.y()) <= t:
                    return name
        if self._rect.contains(p):
            return "move"
        return None

    _CURSORS = {"tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor, "tr": Qt.SizeBDiagCursor,
                "bl": Qt.SizeBDiagCursor, "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor,
                "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor, "move": Qt.SizeAllCursor}

    def hoverMoveEvent(self, e):
        h = self._hit(e.pos())
        self.setCursor(self._CURSORS.get(h, Qt.ArrowCursor))

    def mousePressEvent(self, e):
        h = self._hit(e.pos())
        if h is None or e.button() != Qt.LeftButton:
            e.ignore()
            return
        self._drag = (h, e.pos(), QRectF(self._rect))

    def mouseMoveEvent(self, e):
        if not self._drag:
            return
        h, start, r0 = self._drag
        d = e.pos() - start
        r = QRectF(r0)
        if h == "move":
            r.translate(d)
        else:
            if "l" in h:
                r.setLeft(min(r0.left() + d.x(), r0.right() - 10))
            if "r" in h:
                r.setRight(max(r0.right() + d.x(), r0.left() + 10))
            if "t" in h:
                r.setTop(min(r0.top() + d.y(), r0.bottom() - 10))
            if "b" in h:
                r.setBottom(max(r0.bottom() + d.y(), r0.top() + 10))
        self.setRect(r)
        self.changed.emit(self.rect())

    def mouseReleaseEvent(self, e):
        if self._drag:
            self._drag = None
            self.committed.emit(self.rect())


class ImageView(QGraphicsView):
    nudge = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#202020"))
        self.pix = QGraphicsPixmapItem()
        self.pix.setTransformationMode(Qt.SmoothTransformation)
        self.scene().addItem(self.pix)
        self.shade = QGraphicsPathItem()
        self.shade.setBrush(QColor(0, 0, 0, 150))
        self.shade.setPen(Qt.NoPen)
        self.shade.setZValue(5)
        self.scene().addItem(self.shade)
        self.crop_outline = QGraphicsPolygonItem()
        pen = QPen(QColor("#00e676"), 2, Qt.DashLine)
        pen.setCosmetic(True)
        self.crop_outline.setPen(pen)
        self.crop_outline.setZValue(6)
        self.scene().addItem(self.crop_outline)
        self.box = BoxItem()
        self.scene().addItem(self.box)
        self.box.hide()
        self._img_size = (1, 1)

    def set_image(self, qimg: QImage, full_w: int, full_h: int, fit: bool):
        self.pix.setPixmap(QPixmap.fromImage(qimg))
        self.pix.setScale(full_w / qimg.width())
        self._img_size = (full_w, full_h)
        self.scene().setSceneRect(QRectF(-full_w * 0.05, -full_h * 0.05, full_w * 1.1, full_h * 1.1))
        if fit:
            self.fit()

    def fit(self):
        w, h = self._img_size
        self.fitInView(QRectF(0, 0, w, h), Qt.KeepAspectRatio)

    def set_crop(self, poly: QPolygonF | None):
        w, h = self._img_size
        if poly is None:
            self.shade.setPath(QPainterPath())
            self.crop_outline.setPolygon(QPolygonF())
            return
        path = QPainterPath()
        path.addRect(QRectF(0, 0, w, h))
        inner = QPainterPath()
        inner.addPolygon(poly)
        inner.closeSubpath()
        self.shade.setPath(path.subtracted(inner))
        self.crop_outline.setPolygon(poly)

    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self.box.prepareGeometryChange()

    def keyPressEvent(self, e):
        step = 10 if e.modifiers() & Qt.ShiftModifier else 1
        keys = {Qt.Key_Left: (-step, 0), Qt.Key_Right: (step, 0), Qt.Key_Up: (0, -step), Qt.Key_Down: (0, step)}
        if e.key() in keys:
            self.nudge.emit(*keys[e.key()])
            return
        super().keyPressEvent(e)

    def mousePressEvent(self, e):
        item = self.itemAt(e.position().toPoint())
        if item is self.box and self.box._hit(self.mapToScene(e.position().toPoint())):
            self.setDragMode(QGraphicsView.NoDrag)
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        self.setDragMode(QGraphicsView.ScrollHandDrag)


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------
EMPTY_DESC = "Ukuran file: —<br>Waktu proses: —<br>Ketepatan alignment: —"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Photo Align & Crop")
        self.resize(1500, 950)
        self.pool = QThreadPool.globalInstance()
        self.task: Task | None = None
        self.photos: list[Photo] = []
        self.positions: list[Position] = []
        self.next_pid = 0
        self.box_ref: tuple[float, float, float, float] | None = None
        self.plan: CropPlan | None = None
        self.deflate_ratio: float | None = None
        self.hq_ratio: float | None = None
        self.bench: dict | None = None   # {fmt: (seconds, bytes)} for one real photo
        self._bench_gen = 0
        self.view_cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self.current: Photo | None = None
        self.panel_ref = None
        self._realign_pending = False
        self.in_dirs: set[Path] = set()
        self._build_ui()
        self._set_busy(False)

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        tb = QToolBar("Utama")
        tb.setMovable(False)
        self.addToolBar(tb)
        a_folder = QAction("📂 Buka folder…", self)
        a_folder.setShortcut(QKeySequence.Open)
        a_folder.triggered.connect(self.open_folder)
        a_files = QAction("🖼 Pilih foto…", self)
        a_files.triggered.connect(self.open_files)
        self.a_reanalyse = QAction("🔍 Analisis ulang", self)
        self.a_reanalyse.triggered.connect(self.reanalyse)
        for a in (a_folder, a_files, self.a_reanalyse):
            tb.addAction(a)
        tb.addSeparator()
        tb.addWidget(QLabel(" Toleransi geser "))
        self.sp_tol = QDoubleSpinBox()
        self.sp_tol.setRange(0.5, 200)
        self.sp_tol.setValue(4.0)
        self.sp_tol.setSuffix(" px")
        self.sp_tol.setToolTip("Perubahan lebih besar dari ini (di bagian mana pun dari foto) dianggap posisi kamera berubah.")
        tb.addWidget(self.sp_tol)
        tb.addWidget(QLabel("  Jeda dicek ≥ "))
        self.sp_gap = QDoubleSpinBox()
        self.sp_gap.setRange(0, 10000)
        self.sp_gap.setValue(5)
        self.sp_gap.setSuffix(" menit")
        self.sp_gap.setToolTip("Jeda waktu antar foto (EXIF) sebesar ini biasanya tanda ganti baterai: "
                               "foto setelahnya selalu dicek teliti.")
        tb.addWidget(self.sp_gap)

        # left: positions/photos
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Foto", "Waktu", "Jeda", "Perubahan"])
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.currentItemChanged.connect(self._tree_current)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tree.setIconSize(cv_icon_size())
        left = QDockWidget("Posisi kamera", self)
        left.setFeatures(QDockWidget.DockWidgetMovable)
        lw = QWidget()
        ll = QVBoxLayout(lw)
        ll.setContentsMargins(4, 4, 4, 4)
        hint = QLabel("Klik kanan foto untuk memindah ke posisi lain.")
        hint.setStyleSheet("color: gray")
        ll.addWidget(self.tree)
        ll.addWidget(hint)
        left.setWidget(lw)
        left.setMinimumWidth(520)
        self.addDockWidget(Qt.LeftDockWidgetArea, left)

        # centre: viewer
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.cb_overlay = QCheckBox("Overlay vs referensi")
        self.cb_overlay.setToolTip("Merah = foto referensi, biru-hijau = foto ini, setelah diselaraskan.\n"
                                   "Kalau abu-abu (tanpa pinggiran warna), alignment pas.")
        self.cb_overlay.toggled.connect(lambda *_: self._refresh_view(fit=False))
        b_fit = QPushButton("Pas layar")
        b_fit.clicked.connect(lambda: self.view.fit())
        bar.addWidget(self.cb_overlay)
        legend = QLabel("  Kuning = layar eksperimen (terdeteksi otomatis) · hijau putus-putus = hasil crop")
        legend.setStyleSheet("color: gray")
        bar.addWidget(legend)
        bar.addStretch(1)
        bar.addWidget(b_fit)
        cl.addLayout(bar)
        self.view = ImageView()
        self.view.box.setAcceptedMouseButtons(Qt.NoButton)  # detected automatically, not editable
        self.view.box.setAcceptHoverEvents(False)
        self.view.box.resizable = False
        cl.addWidget(self.view, 1)
        self.lbl_view = QLabel()
        self.lbl_view.setWordWrap(True)
        cl.addWidget(self.lbl_view)
        self.setCentralWidget(centre)

        # right: crop + output
        right = QDockWidget("Crop dan simpan", self)
        right.setFeatures(QDockWidget.DockWidgetMovable)
        rw = QWidget()
        rl = QVBoxLayout(rw)

        gb = QGroupBox("Crop")
        f = QFormLayout(gb)
        self.rb_crop = QRadioButton("Crop saja — piksel asli, tanpa resampling")
        self.rb_resample = QRadioButton("Koreksi skala && rotasi — resampling (Lanczos)")
        self.rb_crop.setChecked(True)
        self.rb_resample.setToolTip("Untuk posisi yang zoom/rotasinya berubah. Piksel diinterpolasi "
                                    "(kualitas sedikit berubah), output TIFF.")
        g2 = QButtonGroup(self)
        g2.addButton(self.rb_crop)
        g2.addButton(self.rb_resample)
        g2.buttonToggled.connect(lambda *_: self._mode_changed())
        f.addRow(self.rb_crop)
        f.addRow(self.rb_resample)
        self.lbl_plan = QLabel("—")
        self.lbl_plan.setWordWrap(True)
        self.lbl_plan.setTextFormat(Qt.RichText)
        f.addRow(self.lbl_plan)
        rl.addWidget(gb)

        gb2 = QGroupBox("Format output")
        v2 = QVBoxLayout(gb2)
        self.fmt_buttons: dict[str, QRadioButton] = {}
        self.fmt_desc: dict[str, QLabel] = {}
        g3 = QButtonGroup(self)
        hdr = QLabel("TIFF dan JPEG lossless <b>tanpa penurunan kualitas</b>.")
        hdr.setWordWrap(True)
        v2.addWidget(hdr)
        for key, (label, _) in core.FORMATS.items():
            rb = QRadioButton(label)
            self.fmt_buttons[key] = rb
            g3.addButton(rb)
            v2.addWidget(rb)
            desc = QLabel(EMPTY_DESC)
            desc.setWordWrap(True)
            desc.setTextFormat(Qt.RichText)
            desc.setStyleSheet("color: gray; margin-left: 22px; margin-bottom: 6px")
            v2.addWidget(desc)
            self.fmt_desc[key] = desc
        self.fmt_buttons["tiff"].setChecked(True)
        g3.buttonToggled.connect(lambda *_: self._update_plan())
        self.lbl_fmt_note = QLabel()
        self.lbl_fmt_note.setWordWrap(True)
        self.lbl_fmt_note.setStyleSheet("color: gray")
        v2.addWidget(self.lbl_fmt_note)
        rl.addWidget(gb2)

        gb3 = QGroupBox("Simpan ke")
        v3 = QVBoxLayout(gb3)
        h3 = QHBoxLayout()
        self.ed_out = QLineEdit()
        self.ed_out.textChanged.connect(self._update_disk)
        b_out = QPushButton("…")
        b_out.setFixedWidth(32)
        b_out.clicked.connect(self._choose_out)
        h3.addWidget(self.ed_out)
        h3.addWidget(b_out)
        v3.addLayout(h3)
        self.lbl_disk = QLabel()
        v3.addWidget(self.lbl_disk)
        rl.addWidget(gb3)

        self.b_run = QPushButton("✂  Crop semua foto")
        self.b_run.setMinimumHeight(40)
        self.b_run.clicked.connect(self.run_export)
        rl.addWidget(self.b_run)
        self.export_box = QWidget()
        ev = QVBoxLayout(self.export_box)
        ev.setContentsMargins(0, 4, 0, 0)
        self.export_bar = QProgressBar()
        self.export_bar.setRange(0, 1000)
        self.export_bar.setMinimumHeight(28)
        self.export_bar.setTextVisible(True)
        self.export_lbl = QLabel()
        self.export_lbl.setWordWrap(True)
        b_stop = QPushButton("Batal")
        b_stop.clicked.connect(self._cancel)
        ev.addWidget(self.export_bar)
        ev.addWidget(self.export_lbl)
        ev.addWidget(b_stop)
        self.export_box.hide()
        rl.addWidget(self.export_box)
        rl.addStretch(1)
        right.setWidget(rw)
        right.setMinimumWidth(360)
        self.addDockWidget(Qt.RightDockWidgetArea, right)

        # status
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(300)
        self.progress.setRange(0, 1000)
        self.b_cancel = QPushButton("Batal")
        self.b_cancel.clicked.connect(self._cancel)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.b_cancel)
        self.statusBar().showMessage("Buka folder berisi foto untuk mulai.")

    # ------------------------------------------------------------- helpers
    @property
    def W(self):
        return self.photos[0].width if self.photos else 1

    @property
    def H(self):
        return self.photos[0].height if self.photos else 1

    def _pos(self, pid) -> Position:
        return next(p for p in self.positions if p.pid == pid)

    def _fmt(self) -> str:
        return next(k for k, b in self.fmt_buttons.items() if b.isChecked())

    def _mode(self) -> str:
        return "resample" if self.rb_resample.isChecked() else "crop"

    def _mcu(self):
        if self._mode() == "crop" and self._fmt() == "jpeg":
            jp = [p for p in self.photos if p.is_jpeg]
            if jp:
                return (max(p.mcu[0] for p in jp), max(p.mcu[1] for p in jp))
        return None

    def _set_busy(self, busy: bool, cancellable=True):
        self.progress.setVisible(busy)
        self.b_cancel.setVisible(busy and cancellable)
        self.b_run.setEnabled(not busy and bool(self.photos))
        self.a_reanalyse.setEnabled(not busy and bool(self.photos))
        if not busy:
            self.progress.setValue(0)

    def _start(self, fn, on_done, label, big=False):
        if self.task is not None:
            QMessageBox.information(self, "Sibuk", "Tunggu proses yang sedang berjalan selesai dulu.")
            return
        t = Task(fn)
        t.signals.progress.connect(lambda f, m: (self.progress.setValue(int(f * 1000)),
                                                 self.statusBar().showMessage(m)))
        if big:
            self.export_bar.setValue(0)
            self.export_bar.setFormat("%p%")
            self.export_lbl.setText(label + "…")
            self.export_box.show()
            t.signals.progress.connect(lambda f, m: (self.export_bar.setValue(int(f * 1000)),
                                                     self.export_lbl.setText(m)))

        def done(res):
            self.task = None
            if big:
                self.export_box.hide()
            try:
                on_done(res)
            finally:
                if self.task is None:
                    self._set_busy(False)

        def failed(msg):
            self.task = None
            if big:
                self.export_box.hide()
            self._set_busy(False)
            self.statusBar().showMessage(msg)
            if msg != "Dibatalkan.":
                QMessageBox.warning(self, label, msg)

        t.signals.done.connect(done)
        t.signals.failed.connect(failed)
        self.task = t
        self._set_busy(True)
        if big:  # the big bar in the right panel replaces the small one in the status bar
            self.progress.hide()
            self.b_cancel.hide()
        self.statusBar().showMessage(label + "…")
        self.pool.start(t)

    def _cancel(self):
        if self.task:
            self.task.cancel_event.set()
            self.statusBar().showMessage("Membatalkan…")

    # -------------------------------------------------------------- input
    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Pilih folder foto")
        if not d:
            return
        paths = core.list_images(Path(d))
        if not paths:
            QMessageBox.information(self, "Kosong", "Tidak ada foto (jpg/tif/png) di folder itu.")
            return
        self._load(paths)

    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Pilih foto", "",
                                                "Foto (*.jpg *.jpeg *.JPG *.JPEG *.tif *.tiff *.png)")
        if files:
            self._load([Path(f) for f in files])

    def reanalyse(self):
        if self.photos:
            self._load([p.path for p in self.photos])

    def _load(self, paths: list[Path]):
        self.in_dirs = {p.parent.resolve() for p in paths}
        if not self.ed_out.text():
            self.ed_out.setText(str(paths[0].parent / "aligned"))
        st = AnalysisSettings(tol_px=self.sp_tol.value(), gap_min=self.sp_gap.value())
        t0 = time.time()

        def fn(progress, cancelled):
            photos, positions, warnings = core.analyse(paths, st, progress, cancelled)
            panel = None
            if photos:
                progress(1.0, "Mencari layar eksperimen…")
                ref = next(p for p in photos if p.pos == positions[0].pid)
                try:
                    panel = core.detect_panel(ref)
                except Exception:  # noqa: BLE001
                    panel = None
            return photos, positions, warnings, panel

        def done(res):
            photos, positions, warnings, panel = res
            self.photos, self.positions = photos, positions
            self.panel_ref = self._panel_to_ref(panel)
            self.next_pid = max((p.pid for p in positions), default=-1) + 1
            self.view_cache.clear()
            self.box_ref = None
            self.deflate_ratio = None
            self.hq_ratio = None
            self.bench = None
            self._reset_box(update=False)
            self._fill_tree()
            self._update_plan()
            self._measure_formats()
            n_pos = len(positions)
            self.statusBar().showMessage(
                f"{len(photos)} foto, {n_pos} posisi kamera — selesai dalam {time.time() - t0:.0f} detik.")
            if warnings:
                QMessageBox.warning(self, "Perhatian", "\n\n".join(warnings))
            if photos:
                first = self.tree.topLevelItem(0)
                self.tree.setCurrentItem(first.child(0) if first and first.childCount() else first)
                self.view.fit()
                self.align_to_box()

        self._start(fn, done, "Menganalisis foto")

    def _panel_to_ref(self, panel):
        """Detected panel (reference photo coords) -> reference frame, clipped to the shared area."""
        if not panel or not self.positions:
            return None
        inv = self.positions[0].inverse()
        c = cv2.transform(np.array([[[panel[0], panel[1]], [panel[2], panel[3]]]], np.float64), inv)[0]
        ox0, oy0, ox1, oy1 = core.overlap_box(self.positions, self.W, self.H)
        x0, y0 = max(c[0, 0], ox0), max(c[0, 1], oy0)
        x1, y1 = min(c[1, 0], ox1), min(c[1, 1], oy1)
        if x1 - x0 < 50 or y1 - y0 < 50:
            return None
        return (float(x0), float(y0), float(x1), float(y1))

    # ------------------------------------------------- align to box content
    def align_to_box(self):
        """Re-measure every position using only what is inside the important box."""
        if not self.positions or not self.box_ref or len(self.positions) < 2:
            return
        if self.task is not None:
            self._realign_pending = True
            return
        self._realign_pending = False
        box = tuple(self.box_ref)
        ref_pos = self.positions[0]
        ref = next(p for p in self.photos if p.pos == ref_pos.pid)
        jobs = []
        for pos in self.positions[1:]:
            if pos.edited:
                continue
            rep = next((p for p in self.photos if p.pos == pos.pid), None)
            if rep is not None:
                jobs.append((pos.pid, rep, pos.M_auto.copy()))

        def fn(progress, cancelled):
            out = {}
            for i, (pid, rep, M0) in enumerate(jobs):
                progress(i / max(1, len(jobs)), f"Menyelaraskan ke isi kotak {i + 1}/{len(jobs)}…")
                if cancelled():
                    raise core.Cancelled()
                M, n = core.align_in_box(ref, ref_pos.M, rep, M0, box)
                out[pid] = (M, n, M0)
            return out

        def done(res):
            for pos in self.positions:
                pos.box_status = None
            for pid, (M, n, M0) in res.items():
                try:
                    pos = self._pos(pid)
                except StopIteration:
                    continue
                if M is None:
                    pos.M = M0.copy()  # fall back to the whole-photo measurement
                    pos.box_status = ("fail", 0.0)
                    continue
                d = core.box_disp(M0, M, box)
                pos.M = M
                pos.box_status = ("moved" if d >= 1.0 else "ok", d)
            for pos in self.positions[1:]:
                if pos.edited:
                    pos.box_status = ("manual", 0.0)
            self._show_align_result()
            self._after_geometry_change()
            if self._realign_pending:
                self.align_to_box()

        self._start(fn, done, "Menyelaraskan ke isi kotak")

    def _show_align_result(self):
        parts = []
        for pos in self.positions[1:]:
            st = getattr(pos, "box_status", None)
            if not st:
                continue
            kind, d = st
            if kind == "ok":
                parts.append(f"<span style='color:#59a14f'>✔ {pos.label}: sudah pas (beda {d:.1f} px dari hasil seluruh foto)</span>")
            elif kind == "moved":
                parts.append(f"<span style='color:#f28e2b'>↔ {pos.label}: digeser {d:.1f} px supaya isi kotak pas</span>")
            elif kind == "manual":
                parts.append(f"<span style='color:gray'>{pos.label}: koreksi manual dipertahankan</span>")
            else:
                parts.append(f"<span style='color:#e15759'>✖ {pos.label}: isi kotak kurang detail, "
                             f"dipakai hasil seluruh foto — cek pakai overlay</span>")
        self.align_note = "<br>".join(parts)

    def _measure_formats(self):
        """Save one real photo in every format (in the background) to time it and size it."""
        self._bench_gen += 1
        gen = self._bench_gen
        self.bench = None
        self._update_estimates()
        if not self.photos or not self.plan:
            return
        photos, plan = list(self.photos), self.plan
        jt = core.find_jpegtran()

        def fn(progress, cancelled):
            return core.benchmark(photos, plan, jt, lambda: gen != self._bench_gen or cancelled())

        def done(r):
            if gen != self._bench_gen:
                return  # plan changed meanwhile; a newer measurement is running
            self.bench = r
            raw = plan.w * plan.h * 3 + 64 * 1024
            if "tiff_deflate" in r:
                self.deflate_ratio = r["tiff_deflate"][1] / raw
            if "jpeg_hq" in r:
                self.hq_ratio = r["jpeg_hq"][1] / raw
            self._update_estimates()

        t = Task(fn)
        t.setAutoDelete(False)
        self._bench_task = t  # keep a reference so the signals survive
        t.signals.done.connect(done)
        self.pool.start(t)

    # --------------------------------------------------------------- tree
    def _fill_tree(self):
        cur = self.current
        self.tree.blockSignals(True)
        self.tree.clear()
        by_pos = {p.pid: [] for p in self.positions}
        for ph in self.photos:
            by_pos.setdefault(ph.pos, []).append(ph)
        for i, pos in enumerate(self.positions):
            items = by_pos.get(pos.pid, [])
            top = QTreeWidgetItem([f"{pos.label} — {len(items)} foto  ·  {self._pos_desc(pos, i)}"])
            top.setData(0, Qt.UserRole, ("pos", pos.pid))
            top.setForeground(0, QBrush(pos_color(i)))
            f = top.font(0)
            f.setBold(True)
            top.setFont(0, f)
            self.tree.addTopLevelItem(top)
            top.setFirstColumnSpanned(True)
            for ph in items:
                gap = ""
                if ph.gap_s is not None:
                    gap = (f"{ph.gap_s / 60:.0f} mnt" if ph.gap_s >= 60 else f"{ph.gap_s:.0f} dtk")
                    if ph.gap_s >= self.sp_gap.value() * 60:
                        gap = "⏱ " + gap
                chg = ""
                if ph.checked and ph.change_prev is not None:
                    chg = "tidak cocok" if math.isinf(ph.change_prev) else f"{ph.change_prev:.1f} px"
                elif ph.shift_prev is not None:
                    chg = f"~{math.hypot(*ph.shift_prev):.1f} px"
                it = QTreeWidgetItem([ph.name, ph.time.strftime("%Y-%m-%d %H:%M:%S"), gap, chg])
                it.setData(0, Qt.UserRole, ("photo", ph))
                if ph.thumb is not None:
                    it.setIcon(0, QIcon(QPixmap.fromImage(to_qimage(core._tiny(ph.thumb, 64)))))
                top.addChild(it)
                if ph is cur:
                    self.tree.setCurrentItem(it)
            top.setExpanded(True)
        for c in range(1, 4):
            self.tree.resizeColumnToContents(c)
        self.tree.blockSignals(False)

    def _pos_desc(self, pos: Position, i: int) -> str:
        if i == 0 and np.allclose(pos.M, core.IDENTITY):
            return "referensi"
        c = self._box_center()
        dx, dy = pos.shift_at(c)
        s = f"geser ({dx:+d}, {dy:+d}) px"
        if abs(pos.scale - 1) > 1e-4:
            s += f" · skala {pos.scale * 100:.2f}%"
        if abs(pos.angle) > 0.005:
            s += f" · rot {pos.angle:+.3f}°"
        if pos.edited:
            s += " · dikoreksi"
        return s

    def _tree_current(self, item, _prev):
        if item is None:
            return
        kind, obj = item.data(0, Qt.UserRole)
        if kind == "pos":
            ph = next((p for p in self.photos if p.pos == obj), None)
        else:
            ph = obj
        if ph is not None:
            fit = self.current is None
            self.current = ph
            self._refresh_view(fit=fit)

    def _selected_photos(self) -> list[Photo]:
        out = []
        for it in self.tree.selectedItems():
            kind, obj = it.data(0, Qt.UserRole)
            if kind == "photo":
                out.append(obj)
            else:
                out.extend(p for p in self.photos if p.pos == obj)
        seen, res = set(), []
        for p in out:
            if id(p) not in seen:
                seen.add(id(p))
                res.append(p)
        return res

    def _tree_menu(self, point):
        sel = self._selected_photos()
        if not sel or self.task:
            return
        m = QMenu(self)
        sub = m.addMenu(f"Pindahkan {len(sel)} foto ke")
        for pos in self.positions:
            a = sub.addAction(pos.label)
            a.triggered.connect(lambda _=False, pid=pos.pid: self._move(sel, pid))
        sub.addSeparator()
        a_new = sub.addAction("Posisi baru (ukur otomatis)")
        a_new.triggered.connect(lambda: self._move_new(sel))
        m.exec(self.tree.viewport().mapToGlobal(point))

    def _move(self, photos, pid):
        for p in photos:
            p.pos = pid
        self._cleanup_positions()

    def _move_new(self, photos):
        ref = next(p for p in self.photos if p.pos == self.positions[0].pid)
        target = photos[0]

        def fn(progress, cancelled):
            progress(0.3, "Mengukur posisi baru…")
            return core.align_photo(ref, target)

        def done(M):
            if M is None:
                QMessageBox.warning(self, "Gagal", "Foto tidak bisa dicocokkan otomatis; "
                                    "dibuat tanpa geser, silakan koreksi manual.")
                M = core.IDENTITY.copy()
            pos = Position(pid=self.next_pid, M=compose_ref(self.positions[0].M, M))
            self.next_pid += 1
            self.positions.append(pos)
            for p in photos:
                p.pos = pos.pid
            self._cleanup_positions()

        self._start(fn, done, "Mengukur posisi")

    def _cleanup_positions(self):
        used = {p.pos for p in self.photos}
        self.positions = [p for p in self.positions if p.pid in used]
        core.relabel(self.positions)
        self._after_geometry_change()

    def _after_geometry_change(self):
        self._fill_tree()
        self._update_plan()

    # --------------------------------------------------------------- box
    def _box_center(self):
        if not self.box_ref:
            return (self.W / 2, self.H / 2)
        x0, y0, x1, y1 = self.box_ref
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    def _reset_box(self, update=True, whole=False):
        if not self.positions:
            return
        if getattr(self, "panel_ref", None) and not whole:
            self.box_ref = self.panel_ref
        else:
            self.box_ref = core.default_box(self.positions, self.W, self.H, 0,
                                            self._mode(), self._mcu())
        if update:
            self._update_plan()
            self.align_to_box()

    def _box_in_image(self, pos: Position) -> QRectF:
        x0, y0, x1, y1 = self.box_ref
        c = pos.apply([((x0 + x1) / 2, (y0 + y1) / 2)])[0]
        w, h = (x1 - x0) * pos.scale, (y1 - y0) * pos.scale
        return QRectF(c[0] - w / 2, c[1] - h / 2, w, h)

    def _mode_changed(self):
        resample = self._mode() == "resample"
        self.fmt_buttons["jpeg"].setEnabled(not resample)
        if resample and self.fmt_buttons["jpeg"].isChecked():
            self.fmt_buttons["tiff"].setChecked(True)
        self._update_plan()
        self._measure_formats()

    # -------------------------------------------------------------- plan
    def _update_plan(self):
        if not self.positions or not self.box_ref:
            self.plan = None
            self._refresh_view(fit=False)
            return
        margin = 0
        self.plan = core.plan_crop(self.positions, self.W, self.H, self.box_ref, margin,
                                   self._mode(), self._mcu())
        p = self.plan
        lines = []
        if p is None:
            lines.append("<b style='color:#e15759'>Foto-foto ini tidak punya area yang sama sekali "
                         "terlihat di semua posisi, jadi tidak bisa di-crop bersama. Cek pengelompokan "
                         "posisi di panel kiri.</b>")
        else:
            lost = 100 * (1 - p.w * p.h / (self.W * self.H))
            lines.append(f"Ukuran hasil: <b>{p.w} × {p.h}</b> px (terpotong {lost:.1f}% luas)")
            ml, mt, mr, mb = p.margins
            if min(p.margins) >= 0:
                lines.append(f"<span style='color:#59a14f'>✔ Seluruh layar eksperimen masuk, ditambah "
                             f"sisa {min(ml, mr)}–{max(ml, mr)} px kiri/kanan dan {min(mt, mb)}–{max(mt, mb)} px "
                             f"atas/bawah.</span>")
            else:
                lines.append("<span style='color:#f28e2b'>Sebagian tepi layar eksperimen tidak terlihat di "
                             "semua foto, jadi ikut terpotong di sisi itu.</span>")
            ox, oy = p.offcenter
            if abs(ox) >= 1 or abs(oy) >= 1:
                lines.append(f"<span style='color:gray'>Layar eksperimen bergeser {abs(ox):.0f} px horizontal, "
                             f"{abs(oy):.0f} px vertikal dari tengah crop (foto tidak cukup lebar untuk "
                             f"tepat di tengah).</span>")
            if p.mode == "crop":
                bad = [(self._pos(pid), e) for pid, e in p.edge_err.items() if e > 2]
                for pos, e in bad:
                    why = ""
                    if abs(pos.scale - 1) > 2e-4 or abs(pos.angle) > 0.01:
                        why = f" (skala {pos.scale * 100:.2f}%, rot {pos.angle:+.3f}°)"
                    elif p.lossless_jpeg:
                        why = " (pembulatan blok JPEG)"
                    lines.append(f"<span style='color:#f28e2b'>⚠ {pos.label}: tepi crop meleset "
                                 f"s/d {e:.0f} px{why}</span>")
                if any(abs(pos.scale - 1) > 2e-4 or abs(pos.angle) > 0.01 for pos, _ in bad):
                    lines.append("Pilih <i>Koreksi skala & rotasi</i> supaya seluruh area pas.")
            else:
                n_rs = sum(1 for ph in self.photos if ph.pos in p.warp)
                lines.append(f"{n_rs} foto diresampling, {len(self.photos) - n_rs} foto crop murni.")
        self.lbl_plan.setText("<br>".join(lines))
        self._update_estimates()
        self._fill_tree()
        self._refresh_view(fit=False)

    def _update_estimates(self):
        p = self.plan
        if p is None or not self.photos:
            for d in self.fmt_desc.values():
                d.setText(EMPTY_DESC)
            self.lbl_fmt_note.setText("")
            self._update_disk()
            return
        n = len(self.photos)
        est = core.estimates(self.photos, p.w, p.h, self.deflate_ratio, self.hq_ratio)
        jp = [ph.mcu for ph in self.photos if ph.is_jpeg]
        mx, my = (max(m[0] for m in jp), max(m[1] for m in jp)) if jp else (8, 8)
        for k in core.FORMATS:
            if k == "jpeg" and self._mode() == "resample":
                self.fmt_desc[k].setText("Tidak tersedia saat <i>Koreksi skala & rotasi</i>.")
                continue
            size = f"±{core.human(est[k])} ({core.human(est[k] / n)}/foto)" if est[k] else "menghitung…"
            if self.bench is None:
                dur = "menghitung…"
            elif k in self.bench:
                dur = core.human_time(core.total_seconds(self.bench[k][0], k, self._mode(), n))
            else:
                dur = "—"
            if k == "jpeg" and self._mode() == "crop":
                acc = f"meleset maks. ±{mx // 2} px horizontal, ±{my // 2} px vertikal"
            else:
                acc = "tepat (≤1 px)"
            self.fmt_desc[k].setText(f"Ukuran file: {size}<br>Waktu proses: {dur}<br>Ketepatan alignment: {acc}")
        notes = []
        if self._fmt() == "jpeg":
            n_nonjpeg = sum(1 for ph in self.photos if not ph.is_jpeg)
            if n_nonjpeg:
                notes.append(f"{n_nonjpeg} foto bukan JPEG akan disimpan sebagai TIFF.")
            if not core.find_jpegtran():
                notes.append("jpegtran tidak ditemukan: memakai mode cadangan (lebih lambat, hasil sama).")
        self.lbl_fmt_note.setText("\n".join(notes))
        self._update_disk()

    def _update_disk(self):
        txt = self.ed_out.text().strip()
        if not txt:
            self.lbl_disk.setText("")
            return
        p = Path(txt)
        while not p.exists() and p.parent != p:
            p = p.parent
        try:
            free = shutil.disk_usage(p).free
        except OSError:
            self.lbl_disk.setText("")
            return
        need = None
        if self.plan and self.photos:
            need = core.estimates(self.photos, self.plan.w, self.plan.h, self.deflate_ratio, self.hq_ratio)[self._fmt()]
        s = f"Ruang kosong: {core.human(free)}"
        if need:
            s += f"  ·  butuh ±{core.human(need)}"
            if need > free * 0.95:
                s = f"<span style='color:#e15759'>{s} — tidak cukup!</span>"
        self.lbl_disk.setText(s)

    def _choose_out(self):
        d = QFileDialog.getExistingDirectory(self, "Folder hasil", self.ed_out.text())
        if d:
            self.ed_out.setText(d)

    # -------------------------------------------------------------- view
    def _view_img(self, ph: Photo) -> np.ndarray:
        if ph.path in self.view_cache:
            self.view_cache.move_to_end(ph.path)
            return self.view_cache[ph.path]
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            img = core.imread(ph.path, core.VIEW_FLAG)
        finally:
            QApplication.restoreOverrideCursor()
        self.view_cache[ph.path] = img
        while len(self.view_cache) > 12:
            self.view_cache.popitem(last=False)
        return img

    def _refresh_view(self, fit=False):
        ph = self.current
        if ph is None or not self.positions:
            return
        try:
            pos = self._pos(ph.pos)
        except StopIteration:
            return
        idx = self.positions.index(pos)
        img = self._view_img(ph)
        if self.cb_overlay.isChecked():
            img = self._overlay(ph, pos, img)
        self.view.set_image(to_qimage(img), ph.width, ph.height, fit)

        # important box
        box = self.view.box
        if self.box_ref:
            box.setRect(self._box_in_image(pos))
            box.color = QColor("#ffcc00")
            box.show()
        else:
            box.hide()

        # crop region in this photo
        p = self.plan
        poly = None
        if p is not None:
            if pos.pid in p.origins:
                x, y = p.origins[pos.pid]
                poly = QPolygonF([QPointF(x, y), QPointF(x + p.w, y), QPointF(x + p.w, y + p.h),
                                  QPointF(x, y + p.h)])
            elif pos.pid in p.warp:
                T = p.warp[pos.pid]
                c = np.array([[0, 0], [p.w, 0], [p.w, p.h], [0, p.h]], np.float64)
                q = c @ T[:, :2].T + T[:, 2]
                poly = QPolygonF([QPointF(*pt) for pt in q])
        self.view.set_crop(poly)

        info = f"<b>{ph.name}</b> — {pos.label}"
        if idx == 0 and np.allclose(pos.M, core.IDENTITY):
            info += " (referensi)"
        else:
            info += " · " + self._pos_desc(pos, idx)
        if p is not None and p.mode == "crop":
            e = p.edge_err.get(pos.pid, 0)
            if e > 0.5:
                info += f" · tepi crop meleset s/d {e:.0f} px"
        self.lbl_view.setText(info)

    def _overlay(self, ph: Photo, pos: Position, img: np.ndarray) -> np.ndarray:
        """Red = reference photo mapped into this photo, cyan = this photo."""
        ref_pos = self.positions[0]
        ref_ph = next((p for p in self.photos if p.pos == ref_pos.pid), None)
        if ref_ph is None:
            return img
        ref = cv2.cvtColor(self._view_img(ref_ph), cv2.COLOR_BGR2GRAY)
        cur = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        s = ph.width / img.shape[1]
        if self._mode() == "crop":
            c = self._box_center()
            d0 = ref_pos.shift_at(c)
            d1 = pos.shift_at(c)
            M = np.array([[1.0, 0, d1[0] - d0[0]], [0, 1.0, d1[1] - d0[1]]])
        else:
            M = core.compose(pos.M, ref_pos.inverse())  # reference photo -> this photo
        # display coords: x_full = s * x_disp
        Md = M.copy()
        Md[:, 2] /= s
        warped = cv2.warpAffine(ref, Md, (cur.shape[1], cur.shape[0]), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.merge([cur, cur, warped])

    # ------------------------------------------------------------- export
    def run_export(self):
        if not self.photos:
            QMessageBox.information(self, "Belum ada foto", "Buka folder atau pilih foto dulu.")
            return
        if self.plan is None:
            QMessageBox.warning(self, "Tidak bisa crop",
                                "Tidak ada area yang terlihat di semua foto, jadi tidak bisa di-crop "
                                "bersama. Cek pengelompokan posisi di panel kiri.")
            return
        out_txt = self.ed_out.text().strip()
        if not out_txt:
            QMessageBox.information(self, "Folder hasil", "Pilih folder hasil dulu.")
            return
        out = Path(out_txt)
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Folder hasil", str(e))
            return
        if out.resolve() in self.in_dirs:
            QMessageBox.warning(self, "Folder hasil",
                                "Folder hasil tidak boleh sama dengan folder foto asli "
                                "(supaya foto asli tidak tertimpa). Pilih folder lain.")
            return
        fmt = self._fmt()
        ext = core.FORMATS[fmt][1]
        exist = [ph for ph in self.photos
                 if (out / core.out_name(ph.path, ext)).exists()
                 or (out / core.out_name(ph.path, ".tif")).exists()]
        if exist:
            r = QMessageBox.question(self, "Timpa?", f"{len(exist)} file sudah ada di folder hasil. Timpa?")
            if r != QMessageBox.Yes:
                return
        names = {}
        for ph in self.photos:
            n = core.out_name(ph.path, ext)
            if n in names:
                QMessageBox.warning(self, "Nama bentrok",
                                    f"{ph.name} dan {names[n].name} menghasilkan nama yang sama ({n}).")
                return
            names[n] = ph

        plan, photos, positions = self.plan, list(self.photos), list(self.positions)
        jt = core.find_jpegtran() if fmt == "jpeg" else None

        def fn(progress, cancelled):
            done_n, errors = 0, []
            t0 = time.time()
            with ThreadPoolExecutor(core.WORKERS) as ex:
                futs = {}
                for ph in photos:
                    futs[ex.submit(_guarded, cancelled, core.export_one, ph, plan, fmt, out, jt)] = ph
                for f in as_completed(futs):
                    ph = futs[f]
                    try:
                        f.result()
                    except core.Cancelled:
                        pass
                    except Exception as e:  # noqa: BLE001
                        errors.append(f"{ph.name}: {e}")
                    done_n += 1
                    el = time.time() - t0
                    eta = el / done_n * (len(photos) - done_n)
                    progress(done_n / len(photos),
                             f"Menyimpan {done_n}/{len(photos)} — sisa ±{eta / 60:.1f} menit")
            core.write_log(out / "crop_log.csv", photos, positions, plan, fmt)
            if cancelled():
                raise core.Cancelled()
            return errors, time.time() - t0

        def done(res):
            errors, dt = res
            msg = f"Selesai: {len(photos) - len(errors)} foto disimpan ke\n{out}\nwaktu {dt / 60:.1f} menit."
            msg += "\n\nDetail crop tiap foto ada di crop_log.csv."
            if errors:
                msg += f"\n\n{len(errors)} gagal:\n" + "\n".join(errors[:10])
                QMessageBox.warning(self, "Selesai dengan error", msg)
            else:
                QMessageBox.information(self, "Selesai", msg)
            self.statusBar().showMessage(f"Selesai — {out}")

        self._start(fn, done, "Menyimpan hasil crop", big=True)


def _guarded(cancelled, fn, *args):
    if cancelled():
        raise core.Cancelled()
    return fn(*args)


def compose_ref(M_ref: np.ndarray, M: np.ndarray) -> np.ndarray:
    """M maps the reference *photo* to another photo; return reference frame -> that photo."""
    return core.compose(M, M_ref)


def cv_icon_size():
    from PySide6.QtCore import QSize
    return QSize(48, 32)


def main():
    import sys
    app = QApplication(sys.argv)
    app.setApplicationName("Photo Align & Crop")
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
