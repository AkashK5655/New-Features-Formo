"""FORMO Scanner - desktop application (PySide6 / Qt).

  python gui.py                                   # start, then choose a source
  python gui.py --url http://192.168.0.13:4747/video
  python gui.py --camera 0
  python gui.py --folder test_images              # test mode, no camera needed

Uses the same engine as main.py: camera.py, processor.py, autocapture.py,
session.py and pdf_exporter.py. Keep them, and formo.ico, in the same folder.
Export PDF asks Normal or Searchable (OCR) every time: see export_flow.py.

Where scans are saved:
  * built .exe : a "scans" folder next to FORMO_SCANNER.exe (wherever it was installed)
                 - if that folder is not writable, Documents\\BookScanner\\scans is used
  * python gui.py : a "scans" folder next to gui.py
  * the user can pick another folder with "Change save folder..." (it is remembered)
"""
import argparse
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QIcon, QImage, QKeySequence,
                           QPalette, QPixmap, QShortcut)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFrame,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSlider, QVBoxLayout,
                               QWidget)

import processor as proc
from autocapture import AutoCapture
from camera import Camera, FolderSource, list_cameras
from session import Session
import frame_merge                                          # optional frame averaging
import export_flow                                          # Export PDF: asks Normal / Searchable
import light_meter                                          # live lighting meter
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "checks"))
import book_check                                           # book centre (fold) check
import fold_check                                           # folded corners / edges check
import staple_check                                         # stapled sheets check
from settings_dialog import EnhancementSettingsDialog   # enhancement settings window
import finger_check
import overlap_check
import overlap_loose_addon
import gummed_check
import centre_paper_check
import thread_check                                         # pages tied with thread
import torn_check


APP_NAME = "FORMO Scanner"
PREVIEW_W, PREVIEW_H = 1280, 720
BOX_FULL = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])   # "the whole picture" as corners
TORN_MARGIN = 0.05     # torn_check needs the page outline, so it also sees 5% around the box

# ---------------------------------------------------------------- colours ----
# Lean theme: indigo #4B4E8F + sky blue #6BAED6 on white / light grey
C = {
    # surfaces: light grey window, white panels
    "bg":        "#F3F4F7",   # window
    "bg_deep":   "#E9EBF1",   # live preview
    "card":      "#FFFFFF",   # panels, header
    "base":      "#FFFFFF",   # inputs, lists
    "panel":     "#FFFFFF",   # dropdown popups
    "status":    "#FFFFFF",   # status bar
    "tip":       "#FFFFFF",   # tooltip
    "border":    "#DDE0EA",
    "border_hi": "#DDE0EA",
    "hover_bg":  "#EDEFF6",
    "track":     "#E5E8F0",
    "dis_line":  "#E8EAF1",
    "dis_fill":  "#C5C9D8",
    "idle":      "#A3A9C4",
    # text
    "text":      "#2F3350",
    "text_soft": "#41456A",
    "text_dim":  "#7A7F9E",
    "text_dis":  "#A9AEC4",
    # accents: indigo (main) + sky blue (highlight)
    "accent":    "#6BAED6",   # focus ring / hover
    "select":    "#4B4E8F",   # selection
    "status_tx": "#7A7F9E",
    # buttons: indigo = main actions, light grey = the rest
    "steel":     "#E1E4EF",
    "teal":      "#4B4E8F",
    "red":       "#E1E4EF",
    "slate":     "#E1E4EF",
    "green":     "#4B4E8F",
    "amber":     "#E1E4EF",
    "blue":      "#4B4E8F",
    "violet":    "#E1E4EF",
    "plum":      "#E1E4EF",
    # group titles / controls
    "g_source":  "#4B4E8F",
    "g_scan":    "#4B4E8F",
    "g_auto":    "#4B4E8F",
    "g_focus":   "#4B4E8F",
    # soft text accents
    "t_teal":    "#4B4E8F",
    "t_pink":    "#7A7F9E",
    "t_green":   "#4B4E8F",
    "t_amber":   "#7A7F9E",
    # focus meter
    "ok":        "#4B4E8F",
    "mid":       "#6BAED6",
    "bad":       "#9AA0BA",
}

# OpenCV overlay colours (BGR order): indigo, sky, sky, sky
GREEN, YELLOW, CYAN, RED = (143, 78, 75), (214, 174, 107), (214, 174, 107), (214, 174, 107)


def default_out_root():
    """Where scans go the first time: a 'scans' folder next to the app."""
    if not getattr(sys, "frozen", False):                 # running from Python
        return Path(__file__).resolve().parent / "scans"
    try:                                                  # built .exe: next to FORMO_SCANNER.exe
        d = Path(sys.executable).resolve().parent / "scans"
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".write_test"                         # make sure we are allowed to write here
        probe.write_text("ok")
        probe.unlink()
        return d
    except Exception:                                     # not allowed (for example Program Files)
        return Path.home() / "Documents" / "BookScanner" / "scans"


OUT_ROOT = default_out_root()


def resource_path(name):
    """Find a bundled file (like formo.ico) both when running the script and the .exe."""
    base = getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)
    return str(Path(base) / name)


# ------------------------------------------------------------------ theme ----
APP_QSS = f"""
QWidget {{ font-size: 13px; }}
QToolTip {{ background:{C['tip']}; color:{C['text']}; border:1px solid {C['accent']}; padding:4px; }}
QLabel {{ color:{C['text_soft']}; }}
QLineEdit {{ background:{C['base']}; border:1px solid {C['border']}; border-radius:8px; padding:8px;
            color:{C['text']}; selection-background-color:{C['select']}; }}
QLineEdit:focus {{ border:1px solid {C['accent']}; }}
QComboBox {{ background:{C['base']}; border:1px solid {C['border']}; border-radius:8px;
            padding:6px 10px; color:{C['text']}; }}
QComboBox:hover {{ border:1px solid {C['accent']}; }}
QComboBox QAbstractItemView {{ background:{C['panel']}; color:{C['text']}; border:1px solid {C['border']};
                              selection-background-color:{C['select']}; }}
QCheckBox {{ color:{C['text']}; spacing:8px; }}
QCheckBox::indicator {{ width:18px; height:18px; border-radius:5px; border:2px solid {C['idle']};
                       background:transparent; }}
QCheckBox::indicator:hover {{ border:2px solid {C['accent']}; }}
QCheckBox::indicator:checked {{ background:{C['select']}; border:2px solid {C['select']}; }}
QScrollArea {{ border:none; background:transparent; }}
QScrollBar:vertical {{ background:{C['bg_deep']}; width:10px; border-radius:5px; }}
QScrollBar::handle:vertical {{ background:{C['dis_fill']}; border-radius:5px; min-height:30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QStatusBar {{ background:{C['status']}; color:{C['status_tx']}; }}
QStatusBar QLabel {{ color:{C['status_tx']}; }}
QMessageBox {{ background:{C['panel']}; }}
"""


def apply_theme(app):
    app.setStyle("Fusion")
    p = QPalette()
    roles = {
        QPalette.ColorRole.Window: (243, 244, 247), QPalette.ColorRole.WindowText: (47, 51, 80),
        QPalette.ColorRole.Base: (255, 255, 255), QPalette.ColorRole.AlternateBase: (243, 244, 247),
        QPalette.ColorRole.Text: (47, 51, 80), QPalette.ColorRole.Button: (225, 228, 239),
        QPalette.ColorRole.ButtonText: (47, 51, 80), QPalette.ColorRole.Highlight: (75, 78, 143),
        QPalette.ColorRole.HighlightedText: (255, 255, 255), QPalette.ColorRole.ToolTipBase: (255, 255, 255),
        QPalette.ColorRole.ToolTipText: (47, 51, 80), QPalette.ColorRole.PlaceholderText: (122, 127, 158),
    }
    for role, rgb in roles.items():
        p.setColor(role, QColor(*rgb))
    app.setPalette(p)
    app.setStyleSheet(APP_QSS)


def style_button(btn, color, big=False):
    c = QColor(color)
    light = c.lightness() >= 150
    hover = c.darker(106).name() if light else c.lighter(115).name()
    press = c.darker(120).name()
    fg = "#2F3350" if light else "#FFFFFF"   # dark text on the light buttons
    bd = f"1px solid {C['border']}" if light else "none"
    pad, size = ("11px", "17px") if big else ("7px", "13px")
    btn.setStyleSheet(
        f"QPushButton{{background:{color}; color:{fg}; border:{bd}; border-radius:9px;"
        f" padding:{pad}; font-size:{size}; font-weight:600;}}"
        f"QPushButton:hover{{background:{hover};}}"
        f"QPushButton:pressed{{background:{press};}}")
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)


PAD = 14   # one left/right padding shared by card heading and card body


def style_group(box, color):
    box.setStyleSheet(
        f"QGroupBox{{border:1px solid #000000; border-radius:12px; margin-top:0;"
        f" padding:34px {PAD}px 14px {PAD}px; background:{C['card']};"
        f" font-weight:bold; font-size:13px;}}"
        f"QGroupBox::title{{subcontrol-origin:padding; subcontrol-position:top left;"
        f" left:{PAD}px; top:10px; padding:0; color:{color};}}"
        f"QGroupBox:disabled{{border:1px solid {C['dis_line']};}}"
        f"QGroupBox::title:disabled{{color:{C['text_dis']};}}"
        f"QCheckBox::indicator:checked:disabled{{background:{C['dis_line']}; border:2px solid {C['dis_line']};}}"
        f"QSlider::sub-page:horizontal:disabled{{background:{C['dis_line']};}}"
        f"QSlider::handle:horizontal:disabled{{background:{C['dis_fill']};}}")


def group_layout(box):
    """Vertical layout with no extra margins, so the body lines up with the heading."""
    v = QVBoxLayout(box)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(8)
    return v


def style_slider(s, color):
    s.setStyleSheet(
        f"QSlider::groove:horizontal{{height:6px; background:{C['track']}; border-radius:3px;}}"
        f"QSlider::sub-page:horizontal{{background:{color}; border-radius:3px;}}"
        f"QSlider::handle:horizontal{{background:{color}; width:18px; height:18px;"
        " margin:-6px 0; border-radius:9px;}"
        f"QSlider::sub-page:horizontal:disabled{{background:{C['dis_line']};}}"
        f"QSlider::handle:horizontal:disabled{{background:{C['dis_fill']};}}")


def style_check(chk, color):
    chk.setStyleSheet(
        f"QCheckBox::indicator:checked{{background:{color}; border:2px solid {color};}}"
        f"QCheckBox:disabled{{color:{C['text_dis']};}}"
        f"QCheckBox::indicator:disabled{{border:2px solid {C['dis_line']};}}"
        f"QCheckBox::indicator:checked:disabled{{background:{C['dis_line']}; border:2px solid {C['dis_line']};}}")


class PreviewLabel(QLabel):
    """Shows the live picture and reports mouse positions as 0..1 picture coordinates."""
    pressed = Signal(float, float)
    moved = Signal(float, float)
    released = Signal()

    PLACEHOLDER = ("Welcome to FORMO Scanner\n\n"
                   "Pick a camera, type your phone stream address,\n"
                   "or open a test folder on the right.")

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 240)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(f"background:{C['bg_deep']}; color:{C['text_dim']}; font-size:16px;"
                           " border:1px solid #000000; border-radius:14px;")
        self.reset()

    def reset(self):
        self.clear()
        self.setText(self.PLACEHOLDER)
        self._rect = None  # (x, y, w, h) where the picture sits inside the label

    def show_frame(self, bgr):
        h, w = bgr.shape[:2]
        s = min(self.width() / w, self.height() / h)
        if s <= 0:
            return
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        if (nw, nh) != (w, h):
            bgr = cv2.resize(bgr, (nw, nh),
                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, nw, nh, 3 * nw, QImage.Format.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(img))
        self._rect = ((self.width() - nw) / 2.0, (self.height() - nh) / 2.0, nw, nh)

    def _norm(self, pos):
        if self._rect is None:
            return None
        x, y, w, h = self._rect
        return (min(max((pos.x() - x) / w, 0.0), 1.0), min(max((pos.y() - y) / h, 0.0), 1.0))

    def mousePressEvent(self, e):
        n = self._norm(e.position())
        if n:
            self.pressed.emit(*n)

    def mouseMoveEvent(self, e):
        n = self._norm(e.position())
        if n:
            self.moved.emit(*n)

    def mouseReleaseEvent(self, e):
        self.released.emit()


class MainWindow(QMainWindow):
    focus_done = Signal(object)    # sent by the focus-search thread when it finishes

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QIcon(resource_path("formo.ico")))
        self.setMinimumSize(900, 540)
        self._fit_to_screen()
        self.settings = QSettings("BookScanner", "BookScanner")

        # Where scans are saved: the folder the user chose last time, else the default.
        self.out_root = Path(self.settings.value("out_root", str(OUT_ROOT), str))
        try:
            self.out_root.mkdir(parents=True, exist_ok=True)
        except Exception:                       # saved folder no longer available
            self.out_root = OUT_ROOT
            self.out_root.mkdir(parents=True, exist_ok=True)

        self.src = None
        self.session = Session(self.out_root)
        self.corners = None
        self.manual = False
        self.drag = None
        self.pv_size = (PREVIEW_W, PREVIEW_H)
        self.auto = AutoCapture()
        self.auto.enabled = False
        self.recent = deque(maxlen=5)  # last frames: capture uses the sharpest one
        self._tick_n = 0
        self.sharp_ema = None
        self.sharp_best = 0.0
        self.locked_focus = None       # focus value to hold while autofocus is off
        self._soft = 0                 # how many clarity checks in a row looked soft
        self.focusing = False          # True while "Find sharpest focus" is running
        self.exporting = False         # True while a searchable (OCR) PDF is being made
        self.readback_ok = True        # False if the camera reports a focus value we did not set
        self.focus_done.connect(self._focus_sweep_done)

        self._build_ui()
        self._build_shortcuts()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self.update_controls()

    def _fit_to_screen(self):
        """Never open bigger than the screen (small laptops are 1366x768)."""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1200, 700)
            return
        a = screen.availableGeometry()
        w, h = min(1400, a.width() - 16), min(900, a.height() - 48)
        self.resize(max(w, 900), max(h, 540))
        self.move(a.left() + (a.width() - self.width()) // 2, a.top() + 8)

    def is_small_screen(self):
        screen = QApplication.primaryScreen()
        return screen is not None and screen.availableGeometry().height() < 860

    # ------------------------------------------------------------------ UI --
    def _build_header(self):
        bar = QFrame()
        bar.setFixedHeight(58)
        bar.setObjectName("hdr")
        bar.setStyleSheet(f"QFrame#hdr{{background:{C['card']}; border-bottom:1px solid {C['border']};}}"
                          "QLabel{background:transparent;}")
        h = QHBoxLayout(bar)
        h.setContentsMargins(16, 4, 16, 4)
        pm = QIcon(resource_path("formo.ico")).pixmap(42, 42)
        if not pm.isNull():
            logo = QLabel()
            logo.setPixmap(pm)
            h.addWidget(logo)
        col = QVBoxLayout()
        col.setSpacing(0)
        title = QLabel("FORMO SCANNER")
        title.setStyleSheet("color:#4B4E8F; font-size:21px; font-weight:800;")
        sub = QLabel("Overhead book & document scanning")
        sub.setStyleSheet("color:#7A7F9E; font-size:12px;")
        col.addWidget(title)
        col.addWidget(sub)
        h.addLayout(col)
        h.addStretch(1)
        self.lbl_state = QLabel("")
        h.addWidget(self.lbl_state)
        return bar

    def _build_ui(self):
        self.preview = PreviewLabel()
        self.preview.pressed.connect(self.on_press)
        self.preview.moved.connect(self.on_move)
        self.preview.released.connect(self.on_release)

        self.thumbs = QListWidget()
        self.thumbs.setViewMode(QListWidget.ViewMode.IconMode)
        self.thumbs.setFlow(QListWidget.Flow.LeftToRight)
        self.thumbs.setWrapping(False)
        self.thumbs.setMovement(QListWidget.Movement.Static)
        self.thumbs.setIconSize(QSize(84, 104))
        self.thumbs.setFixedHeight(172)
        self.thumbs.setToolTip("Saved pages - double-click one to open it")
        self.thumbs.setStyleSheet(
            f"QListWidget{{background:{C['base']}; border:1px solid #000000; border-radius:14px; padding:6px;}}"
            "QListWidget::item{color:#41456A; border-radius:9px; padding:4px;}"
            f"QListWidget::item:hover{{background:{C['hover_bg']};}}"
            f"QListWidget::item:selected{{background:{C['select']}; color:#FFFFFF;}}")
        self.thumbs.itemDoubleClicked.connect(self.open_page)

        left = QVBoxLayout()
        left.addWidget(self.preview, 1)
        left.addWidget(self.thumbs)

        # ---- right-hand control panel ----
        panel = QVBoxLayout()
        panel.setSpacing(12)
        panel.setContentsMargins(0, 0, 6, 0)

        # Source
        self.lbl_src = QLabel("No source connected")
        self.lbl_src.setWordWrap(True)
        self.lbl_src.setStyleSheet(f"color:{C['t_teal']}; font-weight:600;")
        g_src = QGroupBox("1  Source")
        style_group(g_src, C["g_source"])
        v = group_layout(g_src)
        v.addWidget(self.lbl_src)
        row = QHBoxLayout()
        self.cmb_cam = QComboBox()
        for i in range(3):
            self.cmb_cam.addItem(f"Camera {i}", i)
        self.btn_find = QPushButton("Find")
        self.btn_find.setToolTip("Look for connected cameras")
        self.btn_find.clicked.connect(self.find_cameras)
        style_button(self.btn_find, C["steel"])
        self.btn_cam = QPushButton("Connect")
        self.btn_cam.setToolTip("Connect to the selected camera")
        self.btn_cam.clicked.connect(self.connect_camera)
        style_button(self.btn_cam, C["teal"])
        row.addWidget(self.cmb_cam, 1)
        row.addWidget(self.btn_find)
        row.addWidget(self.btn_cam)
        v.addLayout(row)
        # Camera resolution
        row_res = QHBoxLayout()
        row_res.addWidget(QLabel("Camera resolution"))

        self.cmb_resolution = QComboBox()
        self.cmb_resolution.addItem("1280 × 720 (HD)", (1280, 720))
        self.cmb_resolution.addItem("1920 × 1080 (Full HD)", (1920, 1080))
        self.cmb_resolution.addItem("2560 × 1440 (2K)", (2560, 1440))
        self.cmb_resolution.addItem("3840 × 2160 (4K)", (3840, 2160))
        self.cmb_resolution.setCurrentIndex(3)

        row_res.addWidget(self.cmb_resolution, 1)
        v.addLayout(row_res)
        self.ed_url = QLineEdit(self.settings.value("url", "", str))
        self.ed_url.setPlaceholderText("Phone stream, e.g. http://192.168.0.13:4747/video")
        self.ed_url.returnPressed.connect(self.connect_url)
        v.addWidget(self.ed_url)
        row2 = QHBoxLayout()
        self.btn_url = QPushButton("Connect phone stream")
        self.btn_url.clicked.connect(self.connect_url)
        style_button(self.btn_url, C["teal"])
        self.btn_disc = QPushButton("Disconnect")
        self.btn_disc.setToolTip("Stop the camera or stream")
        self.btn_disc.clicked.connect(self.disconnect_source)
        style_button(self.btn_disc, C["red"])
        row2.addWidget(self.btn_url, 1)
        row2.addWidget(self.btn_disc)
        v.addLayout(row2)
        self.btn_folder = QPushButton("Open test image folder...")
        self.btn_folder.clicked.connect(self.connect_folder)
        style_button(self.btn_folder, C["slate"])
        v.addWidget(self.btn_folder)
        panel.addWidget(g_src)

        # Scanning
        g_scan = QGroupBox("2  Scanning")
        style_group(g_scan, C["g_scan"])
        v = group_layout(g_scan)
        v.addWidget(QLabel("Clean-up mode"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(proc.MODE_NAMES)
        # Remember the last chosen mode between launches (default: Original).
        # New key: the old "mode" key used different numbers (it had Enhanced).
        saved_mode = self.settings.value("clean_mode", proc.ORIGINAL, int)
        if not 0 <= saved_mode < len(proc.MODE_NAMES):
            saved_mode = proc.ORIGINAL
        self.cmb_mode.setCurrentIndex(saved_mode)
        self.cmb_mode.currentIndexChanged.connect(
            lambda i: self.settings.setValue("clean_mode", i))
        v.addWidget(self.cmb_mode)
        # Clean-up settings window (Original darkening, Mentor, B&W ...)
        self.btn_enh = QPushButton("Clean-up settings...")
        self.btn_enh.setToolTip("Tune Original Color darkening, Enhanced Document and B&W")
        self.btn_enh.clicked.connect(self.open_enh_settings)
        style_button(self.btn_enh, C["steel"])
        v.addWidget(self.btn_enh)
        self.chk_split = QCheckBox("Split two-page spread")
        self.chk_split.setChecked(True)
        style_check(self.chk_split, C["g_scan"])
        v.addWidget(self.chk_split)
        v.addWidget(QLabel("Split position (move the blue line)"))
        self.sld_split = QSlider(Qt.Orientation.Horizontal)
        self.sld_split.setRange(0, 100)
        self.sld_split.setValue(50)
        style_slider(self.sld_split, C["g_scan"])
        v.addWidget(self.sld_split)
        self.chk_manual = QCheckBox("Set page corners by hand (drag the dots)")
        self.chk_manual.toggled.connect(self.toggle_manual)
        style_check(self.chk_manual, C["g_scan"])
        v.addWidget(self.chk_manual)
        # Optional frame averaging (off by default; remembered between launches)
        self.chk_avg = QCheckBox("Combine several frames (cleaner picture)")
        self.chk_avg.setToolTip("Averages several frames of the still page to reduce camera "
                                "noise. Frames where the page moved are skipped. Off = save the "
                                "single sharpest frame.")
        self.chk_avg.setChecked(self.settings.value("avg_frames", False, bool))
        self.chk_avg.toggled.connect(lambda on: self.settings.setValue("avg_frames", on))
        style_check(self.chk_avg, C["g_scan"])
        v.addWidget(self.chk_avg)
        panel.addWidget(g_scan)
                # Warnings: each check can be switched on/off (remembered between launches)
        
        # Detection and Warning: one ON/OFF control
        g_warn = QGroupBox("Detection and Warning")
        style_group(g_warn, C["g_scan"])
        v = group_layout(g_warn)

        self.warn_enabled = QCheckBox("Enable Detection and Warning")
        self.warn_enabled.setChecked(
            self.settings.value("warnings_enabled", True, bool)
        )
        self.warn_enabled.toggled.connect(
            lambda on: self.settings.setValue("warnings_enabled", on)
        )
        style_check(self.warn_enabled, C["g_scan"])
        v.addWidget(self.warn_enabled)

        panel.addWidget(g_warn)


        # Auto-capture
        g_auto = QGroupBox("3  Auto-capture (optional)")
        style_group(g_auto, C["g_auto"])
        v = group_layout(g_auto)
        self.chk_auto = QCheckBox("Save pages automatically")
        self.chk_auto.setToolTip("Works with a camera or phone stream. Off by default. "
                                 "For a USB camera, set the focus first.")
        self.chk_auto.toggled.connect(self.toggle_auto)
        style_check(self.chk_auto, C["g_auto"])
        self.chk_hand = QCheckBox("Wait while a hand is in view")
        self.chk_hand.setChecked(True)
        self.chk_hand.toggled.connect(lambda on: setattr(self.auto, "use_skin", on))
        style_check(self.chk_hand, C["g_auto"])
        v.addWidget(self.chk_auto)
        v.addWidget(self.chk_hand)
        panel.addWidget(g_auto)

        # Focus
        g_focus = QGroupBox("Camera focus")
        style_group(g_focus, C["g_focus"])
        v = group_layout(g_focus)
        self.lbl_focus_note = QLabel("")
        self.lbl_focus_note.setWordWrap(True)
        self.lbl_focus_note.setStyleSheet(f"color:{C['t_pink']}; font-size:12px;")
        v.addWidget(self.lbl_focus_note)
        self.lbl_sharp = QLabel("Sharpness: -")
        self.lbl_sharp.setStyleSheet(f"font-weight:700; color:{C['text']};")
        sharp_tip = ("Picture sharpness compared with the sharpest page seen since focus was locked. "
            "It changes with each page (amount of writing), light and movement, even when "
            "the focus is locked. Act only if it stays below 70% on a normal page.")
        self.lbl_sharp.setToolTip(sharp_tip)
        self.bar_sharp = QProgressBar()
        self.bar_sharp.setToolTip(sharp_tip)
        self.bar_sharp.setRange(0, 100)
        self.bar_sharp.setTextVisible(False)
        self.bar_sharp.setFixedHeight(10)
        self._sharp_color = None
        self._set_sharp_color(C["dis_fill"])
        v.addWidget(self.lbl_sharp)
        v.addWidget(self.bar_sharp)
        # Live lighting meter: good / too dark / too bright / uneven (works on any page)
        self.lbl_light = QLabel("Light: -")
        self.lbl_light.setStyleSheet(f"font-weight:700; color:{C['text']};")
        self.lbl_light.setWordWrap(True)
        light_tip = ("Live check of the light on the page. 'Too bright' means the paper looks "
                     "pure white (lower the lamp). 'Uneven' means one side of the page is "
                     "darker (move the lamps). It works on any page, and best on a blank sheet.")
        self.lbl_light.setToolTip(light_tip)
        self.bar_light = QProgressBar()
        self.bar_light.setToolTip(light_tip)
        self.bar_light.setRange(0, 100)
        self.bar_light.setTextVisible(False)
        self.bar_light.setFixedHeight(10)
        self._light_color = None
        self._light_ema = None
        self._set_light_color(C["dis_fill"])
        v.addWidget(self.lbl_light)
        v.addWidget(self.bar_light)
        self.chk_af =QCheckBox("Autofocus (turn off to set focus by hand)")
        self.chk_af.setChecked(True)
        style_check(self.chk_af, C["g_focus"])
        self.chk_af.toggled.connect(self.toggle_autofocus)
        v.addWidget(self.chk_af)
        self.chk_exp = QCheckBox("Lock brightness (same light on every page)")
        self.chk_exp.setToolTip("Freezes the camera's automatic brightness so every page "
                                "looks equally bright. Turn off if the picture is too dark.")
        style_check(self.chk_exp, C["g_focus"])
        self.chk_exp.toggled.connect(self.toggle_exposure)
        v.addWidget(self.chk_exp)
        v.addWidget(QLabel("Manual focus (USB camera)"))
        self.sld_focus = QSlider(Qt.Orientation.Horizontal)
        self.sld_focus.setRange(0, 1023)     # this camera reports values above 255
        self.sld_focus.setSingleStep(5)
        self.sld_focus.setPageStep(25)
        style_slider(self.sld_focus, C["g_focus"])
        self.sld_focus.valueChanged.connect(self.on_focus_slider)
        v.addWidget(self.sld_focus)
        self.btn_sweep = QPushButton("Find sharpest focus (about 25 s)")
        self.btn_sweep.setToolTip("Autofocus first, then checks focus values around it and keeps the "
                                  "sharpest one. Keep the page still while it runs. USB camera only.")
        self.btn_sweep.clicked.connect(self.focus_sweep)
        style_button(self.btn_sweep, C["steel"])
        v.addWidget(self.btn_sweep)
        self.btn_saved = QPushButton("Use last locked focus")
        self.btn_saved.setToolTip("Re-apply the focus you locked last time. "
                                  "Only valid if the camera height has not changed.")
        self.btn_saved.clicked.connect(self.use_saved_focus)
        style_button(self.btn_saved, C["steel"])
        v.addWidget(self.btn_saved)
        panel.addWidget(g_focus)
        self.g_focus = g_focus

        # Actions
        self.btn_capture = QPushButton("CAPTURE   (Space)")
        self.btn_capture.setToolTip("Scan the page now")
        self.btn_capture.clicked.connect(lambda: self.capture())
        style_button(self.btn_capture, C["green"], big=True)
        self.btn_undo = QPushButton("Undo last   (Z)")
        self.btn_undo.setToolTip("Delete the most recent capture")
        self.btn_undo.clicked.connect(self.undo)
        style_button(self.btn_undo, C["amber"])
        self.btn_pdf = QPushButton("Export PDF   (P)")
        self.btn_pdf.setToolTip("Combine all pages of this session into one PDF "
                                "(asks: normal or searchable)")
        self.btn_pdf.clicked.connect(self.export)
        style_button(self.btn_pdf, C["blue"])
        self.btn_open = QPushButton("Open scan folder")
        self.btn_open.setToolTip("Show the saved pages in File Explorer")
        self.btn_open.clicked.connect(self.open_folder)
        style_button(self.btn_open, C["violet"])
        self.btn_new = QPushButton("New session")
        self.btn_new.setToolTip("Start a fresh set of pages")
        self.btn_new.clicked.connect(self.new_session)
        style_button(self.btn_new, C["plum"])
        self.btn_next = QPushButton("Next test image   (N)")
        self.btn_next.setToolTip("Go to the next image (test folder mode only)")
        self.btn_next.clicked.connect(self.next_image)
        style_button(self.btn_next, C["slate"])
        self.btn_dir = QPushButton("Change save folder...")
        self.btn_dir.setToolTip("Choose where scans are saved (remembered next time)")
        self.btn_dir.clicked.connect(self.choose_save_folder)
        style_button(self.btn_dir, C["slate"])
        grid = QGridLayout()
        grid.setSpacing(8)
        grid.addWidget(self.btn_undo, 0, 0)
        grid.addWidget(self.btn_pdf, 0, 1)
        grid.addWidget(self.btn_open, 1, 0)
        grid.addWidget(self.btn_new, 1, 1)
        grid.addWidget(self.btn_next, 2, 0, 1, 2)
        grid.addWidget(self.btn_dir, 3, 0, 1, 2)
        panel.addStretch(1)

        host = QWidget()
        host.setLayout(panel)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(host)

        # Capture and the action buttons stay pinned below the scrolling settings,
        # so they are always visible whatever the window height.
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(8)
        right.addWidget(scroll, 1)
        right.addWidget(self.btn_capture)
        right.addLayout(grid)
        right_w = QWidget()
        right_w.setFixedWidth(390)
        right_w.setLayout(right)

        body = QWidget()
        lay = QHBoxLayout(body)
        lay.setContentsMargins(14, 12, 14, 8)
        lay.setSpacing(14)
        lay.addLayout(left, 1)
        lay.addWidget(right_w)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())
        root.addWidget(body, 1)
        self.setCentralWidget(central)

        self.lbl_pages = QLabel("Pages: 0")
        self.lbl_pages.setStyleSheet(f"color:{C['t_green']}; font-weight:700; padding:0 10px;")
        self.lbl_auto = QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_auto)
        self.statusBar().addPermanentWidget(self.lbl_pages)
        self.statusBar().showMessage("Ready - connect a source to start")

    def _build_shortcuts(self):
        def sc(key, fn):
            s = QShortcut(QKeySequence(key), self)
            s.activated.connect(fn)
        sc(Qt.Key.Key_Space, lambda: self.capture())
        sc("Z", self.undo)
        sc("P", self.export)
        sc("N", self.next_image)
        sc("Ctrl+Q", self.close)

    # ------------------------------------------------------------- helpers --
    def say(self, msg, ms=5000):
        self.statusBar().showMessage(msg, ms)
        print(msg)

    @property
    def live(self):
        return self.src is not None and self.src.is_live

    def is_stream(self):
        return bool(getattr(self.src, "is_stream", False))

    def mode_index(self):
        return self.cmb_mode.currentIndex()

    def offset_frac(self):
        return (self.sld_split.value() - 50) / 1000.0

    def update_controls(self):
        # Buttons stay clickable; each one explains itself if it cannot act yet.
        self.chk_auto.setEnabled(self.live)
        self.chk_hand.setEnabled(self.live)
        usb = self.usb_cam()
        self.chk_af.setEnabled(usb)
        self.sld_focus.setEnabled(usb and not self.chk_af.isChecked())
        self.btn_sweep.setEnabled(usb and not self.focusing)
        self.btn_saved.setEnabled(usb and not self.focusing)
        self.chk_exp.setEnabled(usb)
        if self.src is None:
            note = "Connect a source to see the sharpness."
        elif self.is_stream():
            note = ("Phone stream: this app cannot change the phone's focus. Tap the page on "
                    "your phone screen to focus (or use DroidCam's focus setting), then "
                    "watch the bar below until it is full.")
        elif self.live:
            note = ("USB camera: set the focus once (Find sharpest focus), then it stays locked. "
                    "The sharpness bar below changes with each page's writing - that is normal.")
        else:
            note = "Test image folder: focus is not used."
        self.lbl_focus_note.setText(note)
        self.lbl_pages.setText(f"Pages: {self.session.page_count}")
        if self.src is None:
            self.lbl_state.setText("●  NO SOURCE")
            self.lbl_state.setStyleSheet(
                f"color:{C['text_dim']}; background:transparent;"
                " padding:5px 14px; font-weight:700;")
        else:
            self.lbl_state.setText("●  CONNECTED" if self.live else "●  TEST FOLDER")
            self.lbl_state.setStyleSheet(
                f"color:{C['g_source']}; background:transparent;"
                " padding:5px 14px; font-weight:700;")

    # ------------------------------------------------------- focus quality --
    def _set_sharp_color(self, color):
        if color == self._sharp_color:
            return
        self._sharp_color = color
        self.bar_sharp.setStyleSheet(
            f"QProgressBar{{background:{C['track']}; border:none; border-radius:5px;}}"
            f"QProgressBar::chunk{{background:{color}; border-radius:5px;}}")

    def _set_light_color(self, color):
        if color == self._light_color:
            return
        self._light_color = color
        self.bar_light.setStyleSheet(
            f"QProgressBar{{background:{C['track']}; border:none; border-radius:5px;}}"
            f"QProgressBar::chunk{{background:{color}; border-radius:5px;}}")

    def reset_light(self):
        self._light_ema = None
        self.bar_light.setValue(0)
        self.lbl_light.setText("Light: -")
        self._set_light_color(C["dis_fill"])

    def update_light(self, pv):
        """Live lighting meter, from the clean preview frame (see light_meter.py)."""
        r = light_meter.light_check(pv, self.corners)
        if r["state"] == "none":
            self.reset_light()
            return
        # Smooth the bar so it does not jump; the words come from the latest check.
        self._light_ema = r["score"] if self._light_ema is None else \
            0.7 * self._light_ema + 0.3 * r["score"]
        color = {"ok": C["ok"], "warn": C["mid"], "bad": C["bad"]}[r["state"]]
        self.bar_light.setValue(int(round(self._light_ema)))
        self.lbl_light.setText(r["text"])
        self._set_light_color(color)

    def reset_sharpness(self):
        self.reset_light()
        self.locked_focus = None
        self._soft = 0
        self.sharp_ema = None
        self.sharp_best = 0.0
        self.bar_sharp.setValue(0)
        self.lbl_sharp.setText("Sharpness: -")
        self._set_sharp_color(C["dis_fill"])

    def update_sharpness(self, pv):
        """Live focus meter: how sharp the picture is compared with the best seen recently."""
        s = proc.sharpness(pv)
        self.sharp_ema = s if self.sharp_ema is None else 0.6 * self.sharp_ema + 0.4 * s
        # While focus is locked the best value does not fade, so blur cannot become "normal".
        fade = 0.995 if self.locked_focus is None else 1.0
        self.sharp_best = max(self.sharp_best * fade, self.sharp_ema)
        pct = int(round(100.0 * self.sharp_ema / max(self.sharp_best, 1e-6)))
        pct = max(0, min(100, pct))
        if pct >= 85:
            word, color = "sharp", C["ok"]
        elif pct >= 60:
            word, color = "ok", C["mid"]
        else:
            word, color = "soft", C["bad"]
        self.bar_sharp.setValue(pct)
        self.lbl_sharp.setText(f"Sharpness: {pct}%  ({word})")
        self._set_sharp_color(color)
        if self.locked_focus is not None:
            # Warn only if it stays soft for about 2 s (a page being turned is ignored).
            self._soft = self._soft + 1 if pct < 70 else 0
            if self._soft and self._soft % 15 == 0:
                self.say("Page looks soft - check it, then press Find sharpest focus if it stays blurry.")

    def hold_focus(self, pos):
        """Remember the focus value and start a new clarity reference for it."""
        self.locked_focus = int(pos)
        self.settings.setValue("locked_focus", int(pos))   # survives closing the app
        self.sharp_ema = None
        self.sharp_best = 0.0
        self._soft = 0

    def keep_focus_locked(self):
        """Some cameras change focus by themselves (for example after a page turn): undo it."""
        if self.locked_focus is None or self.focusing or not self.usb_cam():
            return
        if not self.readback_ok:
            return
        if abs(self.src.get_focus() - self.locked_focus) > 2:
            self.src.set_autofocus(False)
            self.src.set_focus(self.locked_focus)
            self.say("Focus had changed - locked it again.")

    # -------------------------------------------------------------- sources --
    def find_cameras(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cams = list_cameras()
        finally:
            QApplication.restoreOverrideCursor()
        self.cmb_cam.clear()
        for i in cams:
            self.cmb_cam.addItem(f"Camera {i}", i)
        if not cams:
            self.cmb_cam.addItem("No camera found", -1)
            self.say("No camera found. Try the phone stream or a test folder.")
        else:
            self.say(f"Found camera(s): {cams}")

    def open_source(self, factory):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            new = factory()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Cannot open source", str(e))
            return False
        QApplication.restoreOverrideCursor()
        if self.src is not None:
            self.src.close()
        self.src = new
        self.recent.clear()
        self.corners = None
        self.auto.reset()
        self.reset_sharpness()
        self.lbl_src.setText(self.src.info)
        # Auto-capture stays OFF until you tick the box: pages are only saved
        # when you click Capture (or press Space).
        self.chk_auto.blockSignals(True)
        self.chk_auto.setChecked(False)
        self.chk_auto.blockSignals(False)
        self.auto.enabled = False
        if self.live and not self.is_stream():
            self.src.set_autofocus(True)
        self.chk_af.blockSignals(True)
        self.chk_af.setChecked(True)
        self.chk_af.blockSignals(False)
        self.chk_exp.blockSignals(True)
        self.chk_exp.setChecked(False)
        self.chk_exp.blockSignals(False)
        self.update_controls()
        self.say(f"Connected: {self.src.info}")
        return True

    def connect_camera(self):
        idx = self.cmb_cam.currentData()
        if idx is None or idx < 0:
            self.say("No camera selected. Press Find first, or use the phone stream.")
            return
        resolution = self.cmb_resolution.currentData()
        width, height = resolution
        self.open_source(lambda: Camera(int(idx), width=width, height=height))


    def connect_url(self):
        url = self.ed_url.text().strip()
        if not url:
            self.say("Type the phone stream address first.")
            return
        if self.open_source(lambda: Camera(url)):
            self.settings.setValue("url", url)

    def connect_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder of test images or PDFs")
        if folder:
            self.open_source(lambda: FolderSource(folder))

    def disconnect_source(self):
        if self.src is None:
            self.say("Nothing is connected.")
            return
        if self.focusing:
            self.say("Focus search is running - wait a few seconds, then disconnect.")
            return
        self.src.close()
        self.src = None
        self.recent.clear()
        self.corners = None
        self.drag = None
        self.auto.reset()
        self.auto.enabled = False
        self.chk_auto.blockSignals(True)
        self.chk_auto.setChecked(False)
        self.chk_auto.blockSignals(False)
        if self.chk_manual.isChecked():
            self.chk_manual.setChecked(False)
        self.lbl_src.setText("No source connected")
        self.lbl_auto.setText("")
        self.reset_sharpness()
        self.preview.reset()
        self.update_controls()
        self.say("Disconnected")

    # ---------------------------------------------------------------- loop --
    def make_preview(self, frame):
        h, w = frame.shape[:2]
        s = min(PREVIEW_W / w, PREVIEW_H / h, 1.0)
        pv = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
        self.pv_size = (pv.shape[1], pv.shape[0])
        return pv

    def update_auto_corners(self, pv):
        c = proc.detect_page(pv)
        if c is None:
            return
        if self.corners is not None and np.abs(self.corners - c).max() < 0.1:
            self.corners = 0.6 * self.corners + 0.4 * c
        else:
            self.corners = c

    def tick(self):
        if self.src is None:
            return
        frame = self.src.read()
        if frame is None:
            return
        if self.live and (not self.recent or frame is not self.recent[-1]):
            self.recent.append(frame)
        pv = self.make_preview(frame)
        if not self.manual:
            self.update_auto_corners(pv)
        self._tick_n += 1
        if self.live and self._tick_n % 4 == 0:
            self.update_sharpness(pv)
        if self.live and self._tick_n % 8 == 0:        # about 4 times a second
            self.update_light(pv)
        if self._tick_n % 30 == 0:        # about once a second
            self.keep_focus_locked()
        # Auto-capture is paused while the focus search moves the lens.
        if self.live and not self.focusing and self.auto.update(pv):
            self.capture(auto=True)
        self.lbl_auto.setText(self.auto.status_text() if self.live else "")
        self.draw(pv)
        self.preview.show_frame(pv)

    def draw(self, pv):
        pw, ph = self.pv_size
        if self.corners is not None:
            pts = (self.corners * np.array([pw, ph])).astype(np.int32)
            col = YELLOW if self.manual else GREEN
            cv2.polylines(pv, [pts], True, col, 3, cv2.LINE_AA)
            if self.manual:
                for p in pts:
                    cv2.circle(pv, (int(p[0]), int(p[1])), 11, col, -1, cv2.LINE_AA)
            if self.chk_split.isChecked():
                t = 0.5 + self.offset_frac()
                top = pts[0] + (pts[1] - pts[0]) * t
                bot = pts[3] + (pts[2] - pts[3]) * t
                cv2.line(pv, (int(top[0]), int(top[1])), (int(bot[0]), int(bot[1])),
                         CYAN, 2, cv2.LINE_AA)
        else:
            cv2.putText(pv, "No page found - tick 'Set page corners by hand'", (10, ph - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2, cv2.LINE_AA)

    # ---------------------------------------------------- manual corners ----
    def toggle_manual(self, on):
        self.manual = on
        if on and self.corners is None:
            self.corners = np.array([[.1, .1], [.9, .1], [.9, .9], [.1, .9]], dtype=np.float32)
        if not on:
            self.corners = None
        self.say("Drag the four blue dots onto the page corners." if on else "Automatic corners")

    def on_press(self, x, y):
        if not self.manual or self.corners is None:
            return
        d = np.hypot(self.corners[:, 0] - x, self.corners[:, 1] - y)
        if d.min() < 0.05:
            self.drag = int(d.argmin())

    def on_move(self, x, y):
        if self.drag is not None and self.corners is not None:
            self.corners[self.drag] = [x, y]

    def on_release(self):
        self.drag = None

    # ------------------------------------------------------------- actions --
    def toggle_auto(self, on):
        if on and not self.focus_ready():
            # USB camera whose focus has not been set yet: do not start auto-capture.
            self.chk_auto.blockSignals(True)
            self.chk_auto.setChecked(False)
            self.chk_auto.blockSignals(False)
            self.auto.enabled = False
            self.say("Set the focus first: press 'Find sharpest focus', "
                     "then tick this box.", 8000)
            return
        self.auto.enabled = on
        self.auto.reset()
        self.say("Auto-capture on: save the first page with Capture, then turn pages."
                 if on else "Auto-capture off")

    # ----------------------------------------------------------- focus ------
    def focus_ready(self):
        """Auto-capture may run only after focus was set once and locked.
        Phone streams and test folders cannot be focused by this app, so they count as ready."""
        if not self.usb_cam():
            return True
        return self.locked_focus is not None and not self.focusing

    def use_saved_focus(self):
        """Re-apply the focus locked last time (valid only at the same camera height)."""
        if not self.usb_cam():
            self.say("Focus control only works with a USB camera.")
            return
        pos = self.settings.value("locked_focus", None)
        if pos is None:
            self.say("No saved focus yet. Press 'Find sharpest focus' once first.")
            return
        pos = int(pos)
        self.src.set_autofocus(False)
        self.src.set_focus(pos)
        self.chk_af.blockSignals(True)
        self.chk_af.setChecked(False)
        self.chk_af.blockSignals(False)
        self.sld_focus.blockSignals(True)
        self.sld_focus.setValue(max(0, min(1023, pos)))
        self.sld_focus.blockSignals(False)
        self.sld_focus.setEnabled(True)
        self.hold_focus(pos)
        self.say(f"Saved focus {pos} applied. Check the sharpness bar before scanning.")

    def usb_cam(self):
        return self.live and not self.is_stream()

    def toggle_autofocus(self, on):
        if not self.usb_cam():
            return
        if on:
            self.src.set_autofocus(True)
            self.locked_focus = None
            self.sld_focus.setEnabled(False)
        else:
            self.focus_now()          # focus once with the camera's own autofocus, then hold it

    def toggle_exposure(self, on):
        if not self.usb_cam():
            return
        r = None
        if on:
            self.say("Locking brightness... keep the page still (a few seconds)", 10000)
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            QApplication.processEvents()
        try:
            r = self.src.lock_exposure(on)
        finally:
            if on:
                QApplication.restoreOverrideCursor()
        # Brightness changes the sharpness number (not the focus), so start the
        # meter's reference again; otherwise it reads "blurry" or "sharp" wrongly.
        self.sharp_ema = None
        self.sharp_best = 0.0
        self._soft = 0
        if not on:
            self.say("Brightness is automatic again")
        elif r and r[1] is not None and r[2] is not None:
            self.say(f"Brightness locked (exposure {r[0]}, brightness {r[1]:.0f} -> {r[2]:.0f}). "
                     "Untick it if the picture looks wrong.", 10000)
        else:
            self.say("Brightness locked. Untick it if the picture looks wrong.")

    def on_focus_slider(self, value):
        if self.usb_cam() and not self.chk_af.isChecked() and not self.focusing:
            self.src.set_focus(value)
            self.hold_focus(value)

    def focus_now(self):
        """Let the camera focus by itself once, then hold that focus (about 5 s)."""
        self._start_focus_job("Focusing once... keep the page still, with text visible",
                              "autofocus_once", 15000)

    def _lock_focus(self):
        if not self.usb_cam():
            return
        pos = int(self.src.get_focus())
        self.src.set_autofocus(False)
        self.src.set_focus(pos)
        self.chk_af.blockSignals(True)
        self.chk_af.setChecked(False)
        self.chk_af.blockSignals(False)
        self.sld_focus.blockSignals(True)
        self.sld_focus.setValue(max(0, min(1023, pos)))
        self.sld_focus.blockSignals(False)
        self.sld_focus.setEnabled(True)
        self.hold_focus(pos)
        self.say(f"Focus locked at {pos}. You can scan now. Fine-tune with the slider if needed.")

    def focus_sweep(self):
        """Autofocus once, then check values around it and keep the sharpest."""
        self._start_focus_job("Finding the sharpest focus (about 25 s)... keep the page still, "
                              "with text visible", "find_best_focus", 40000)

    def _start_focus_job(self, message, method, ms):
        """Run a slow camera focus routine in a background thread."""
        if not self.usb_cam():
            self.say("Focus control only works with a USB camera. "
                     "For a phone stream, tap the page on the phone screen.")
            return
        if self.focusing:
            return
        self.focusing = True
        self.locked_focus = None
        self.btn_sweep.setEnabled(False)
        self.say(message, ms)
        src = self.src

        def job():                       # background thread: never touch widgets here
            try:
                r = getattr(src, method)()
                v = r[0] if isinstance(r, tuple) else r
            except Exception:
                v = None
            self.focus_done.emit(v)      # the window picks the result up safely

        threading.Thread(target=job, daemon=True).start()

    def _focus_sweep_done(self, v):
        self.focusing = False
        self.btn_sweep.setEnabled(self.usb_cam())
        if not self.usb_cam():           # camera was closed while the routine ran
            return
        if v is None:
            # The focus could not be held. Autofocus was put back on, so the picture is not blurry.
            self.chk_af.blockSignals(True)
            self.chk_af.setChecked(True)
            self.chk_af.blockSignals(False)
            self.sld_focus.setEnabled(False)
            self.locked_focus = None
            self.say("Could not hold the focus. Autofocus stays ON. Put a page with text "
                     "under the camera, keep it still, and press Find sharpest focus again.", 12000)
            return
        self.chk_af.blockSignals(True)
        self.chk_af.setChecked(False)
        self.chk_af.blockSignals(False)
        self.sld_focus.blockSignals(True)
        self.sld_focus.setValue(max(0, min(1023, int(v))))
        self.sld_focus.blockSignals(False)
        self.sld_focus.setEnabled(True)
        # If the camera reports a different number than we set, its read-back is not
        # reliable, so the "focus had changed" check must stay off.
        self.readback_ok = abs(self.src.get_focus() - float(v)) <= 2
        self.hold_focus(v)
        self.say(f"Focus held at {int(v)}. Check the picture is sharp, then scan." +
                 ("" if self.readback_ok else "  (This camera does not report its focus back.)"),
                 10000)

    def grab_burst(self, seconds=0.35, max_frames=10):
        """Collect a few brand-new frames so capture can keep the sharpest one."""
        frames, last = [], None
        end = time.time() + seconds
        while time.time() < end and len(frames) < max_frames:
            f = self.src.read()
            if f is not None and f is not last:
                frames.append(f)
                last = f
            else:
                time.sleep(0.01)
        return frames

    def _fit_dialog(self, dlg):
        """Keep a pop-up window smaller than the screen, so its buttons stay visible."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        a = screen.availableGeometry()                     # screen without the taskbar
        w, h = min(1100, a.width() - 80), min(760, a.height() - 80)
        dlg.setMinimumSize(min(800, w), min(480, h))
        dlg.resize(w, h)
        dlg.move(a.left() + (a.width() - w) // 2, a.top() + 8)

    def open_enh_settings(self):
        """Open the enhancement settings window, with the current page as the sample."""
        sample = None
        frame = self.src.read() if self.src is not None else None
        if frame is not None:
            sample = (proc.warp_page(frame, self.corners)
                      if self.corners is not None else frame)
        self.timer.stop()  # no preview or auto-capture while the window is open
        try:
            dlg = EnhancementSettingsDialog(self, sample_bgr=sample,
                                            mode=self.mode_index())
            self._fit_dialog(dlg)
            dlg.exec()
        finally:
            self.auto.reset()
            self.timer.start(33)

    def capture(self, auto=False):
        if self.src is None:
            self.say("Connect a camera, phone stream or test folder first.")
            return
        if self.focusing:
            self.say("Focus search is running - wait a few seconds.")
            return
        if self.exporting:
            self.say("A searchable PDF is being made - wait until it finishes.")
            return
        t0 = time.time()
        frame = None
        n_avg = 1                      # how many frames were combined (1 = a single frame)
        if self.live:
            if self.chk_avg.isChecked():
                # Several frames of the still page, averaged. Frames where the page moved
                # are skipped; if fewer than 2 are usable, the sharpest single frame is kept.
                frames = list(self.recent) + self.grab_burst(seconds=0.6, max_frames=12)
                frame, n_avg = frame_merge.merge_frames(frames)
            else:
                frame = proc.pick_sharpest(list(self.recent) + self.grab_burst())
        if frame is None:
            frame = self.src.read()
        if frame is None:
            self.say("No picture yet - wait a moment and try again.")
            return
        no_page = self.corners is None
        split = self.chk_split.isChecked()
        issues = self._page_issues(frame, split)   # problems found in this exact capture
        if self._ask_retake(issues):       # operator pressed OK: he will fix it and retake
            self.say("Not saved - fix the page and capture again.", 8000)
            return
        self.timer.stop()  # no new frames while we process and save
        try:
            self.say("Saving...", 60000)
            QApplication.processEvents()
            imgs = proc.process_capture(frame, self.corners, split, self.mode_index(),
                                        self.offset_frac())
            paths = self.session.save(imgs, split)
            self.add_thumbs(paths, imgs)
            self.auto.mark_captured()
            if not self.live:
                self.src.advance()
                if not self.manual:
                    self.corners = None
                self.lbl_src.setText(self.src.info)
            names = ", ".join(p.name for p in paths)
            self.say(("Auto-saved " if auto else "Saved ") + names
                     + f"  ({(time.time() - t0) * 1000:.0f} ms)"
                     + self._darkness_note()
                     + (f"  [{n_avg} frames combined]" if n_avg > 1 else "")
                     + ("  - no page found, saved the full photo" if no_page else "")
                     + ("  - looks soft: press Find sharpest focus"
                        if self.live and self.bar_sharp.value() < 70 else ""))
        except Exception as e:
            QMessageBox.warning(self, "Could not save", str(e))
        finally:
            self.timer.start(33)
        self.update_controls()

    def _box_views(self, frame):
        """Pictures for the warning checks, so nothing outside the blue box can warn.
        Returns (box, torn_view): box = only what is inside the box (flattened like the
        saved scan); torn_view = the same plus TORN_MARGIN all round, because torn_check
        must see the dark table beside the page edge. Both None when there is no box."""
        if self.corners is None:
            return None, None
        h, w = frame.shape[:2]
        src = proc.order_points(np.asarray(self.corners, np.float32) * np.float32([w, h]))
        tl, tr, br, bl = src
        bw = max(2, int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))))
        bh = max(2, int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))))
        mx, my = int(bw * TORN_MARGIN), int(bh * TORN_MARGIN)
        dst = np.float32([[mx, my], [mx + bw - 1, my], [mx + bw - 1, my + bh - 1], [mx, my + bh - 1]])
        torn_view = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(src, dst),
                                        (bw + 2 * mx, bh + 2 * my), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
        return np.ascontiguousarray(torn_view[my:my + bh, mx:mx + bw]), torn_view

    def _page_issues(self, frame, split):
        """Run all the warning checks when Detection and Warning is ON."""
        issues = []

        if not self.warn_enabled.isChecked():
            return issues

        try:
            pv = self.make_preview(frame)
            # cv2.imwrite(
            #     str(Path(__file__).resolve().parent / "debug_last_capture.png"),
            #     pv
            # )
        except Exception:
            return issues

        # Look only inside the blue box. With no box, the checks get the same pictures as before.
        try:
            box, torn_view = self._box_views(frame)
        except Exception as e:
            print("box crop error:", e)
            box, torn_view = None, None
        if box is not None:
            pv, frame, corners = box, box, BOX_FULL       # the crop already IS the box
        else:
            corners, torn_view = self.corners, frame

        try:                                            # pages not flat at the centre
            offset = self.offset_frac() if split else 0.0
            bk = book_check.book_check(pv, corners, offset)
            if bk and bk["state"] in ("warn", "bad"):
                issues.append((
                    "the pages are not flat, so words in the middle may be hidden.",
                    "kindly flatten the pages, then scan again."
                ))
        except Exception as e:
            print("book_check error:", e)

        try:                                            # folded corner or edge
            fd = fold_check.fold_check(pv)
            if fd and fd["state"] == "warn":
                issues.append((
                    "the page is folded, so some words may be hidden.",
                    "kindly unfold the page and flatten it, then scan again."
                ))
        except Exception as e:
            print("fold_check error:", e)

        try:                                            # stapled sheet
            sp = staple_check.staple_check(frame)
            if False and sp and sp["state"] == "warn":
                issues.append((
                    "a stapled sheet is on this page.",
                    "remove the staple - scan the page, staple again after scanning."
                ))
        except Exception as e:
            print("staple_check error:", e)

        try:                                            # finger on the page
            fc = finger_check.finger_check(frame)
            if fc and fc["state"] == "warn":
                issues.append((
                    "your finger is covering the page.",
                    "kindly move it to the blank edge, then scan again."
                ))
        except Exception as e:
            print("finger_check error:", e)

        try:                                            # pages tied with a thread
            th = thread_check.thread_check(frame)
            if th and th["state"] == "warn":
                issues.append((
                    "the pages are tied with a thread, so they cannot lie flat.",
                    "kindly untie the thread, scan the page, then tie the pages again."
                ))
        except Exception as e:
            print("thread_check error:", e)

        try:                                            # problem 5: pages of different sizes overlap
            ov = overlap_check.overlap_check(frame)
            if ov and ov["state"] == "warn":
                issues.append((
                    "pages of different sizes are overlapping each other.",
                    "kindly place one page at a time, then scan again."
                ))
        except Exception as e:
            print("overlap_check error:", e)

        try:                                            # problem 6: photo or paper gummed at the page edge
            gm = gummed_check.gummed_check(frame)
            if gm and gm["state"] == "warn":
                issues.append((
                    "a photo or paper is stuck at the page edge and may cover the writing.",
                    "kindly check the writing under it, then scan again."
                ))
        except Exception as e:
            print("gummed_check error:", e)

        try:                                            # problem 8: gummed paper hanging over the centre
            cp = centre_paper_check.centre_paper_check(frame, corners)
            if False and cp and cp["state"] == "warn":
                # one paper, one message: drop the ones caused by the same paper
                issues = [i for i in issues if not i[0].startswith(
                    ("pages of different sizes", "a photo or paper is stuck",
                     "the pages are not flat"))]
                issues.append((
                    "a pasted paper is hanging over the centre and may cover the writing.",
                    "kindly open it flat or lift it, then scan again."
                ))
        except Exception as e:
            print("centre_paper_check error:", e)

        try:                                            # problem 9: loose paper inside the register
            centre_found = any(i[0].startswith("a pasted paper is hanging") for i in issues)
            if not centre_found and overlap_loose_addon.overlap_check(frame)["state"] == "warn":
                # same paper as problems 5 and 6, so show only this message
                issues = [i for i in issues if not i[0].startswith(
                    ("pages of different sizes", "a photo or paper is stuck"))]
                issues.append((
                    "a loose paper is lying inside the page and may cover the writing.",
                    "remove it, scan the page, then scan the paper separately."
                ))
        except Exception as e:
            print("loose paper check error:", e)

        # problem 10: tied paper (ticked by the operator), never say "remove it"
        tied_box = getattr(self, "chk_tied", None)
        if tied_box is not None and tied_box.isChecked():
            issues = [i for i in issues if not i[0].startswith(
                ("pages of different sizes", "a photo or paper is stuck",
                 "a loose paper is lying", "a pasted paper is hanging",
                 "the pages are tied"))]
        try:                                            # problem 11: torn, rolled or folded-in page
            tc = torn_check.torn_check(torn_view)
            if tc and tc["state"] == "warn":
                # the same damage also sets off these two, so drop them
                issues = [i for i in issues if not i[0].startswith(
                    ("the page is folded", "a photo or paper is stuck"))]
                issues.append((
                    "the page is torn or folded at the edge, so writing may be hidden or missing.",
                    "kindly open the fold, hold the torn part flat, then scan again."
                ))
        except Exception as e:
            print("torn_check error:", e)
                # one problem, one message
        if any(i[0].startswith("the pages are tied") for i in issues):
            issues = [i for i in issues if not i[0].startswith(
                ("a pasted paper is hanging", "a loose paper is lying",
                 "a photo or paper is stuck", "pages of different sizes", "the page is torn"))]
        try:                                    # paper on the page, but not over the centre
            if any(i[0].startswith("a pasted paper is hanging") for i in issues) \
                    and not centre_paper_check.paper_crosses_centre(frame, corners):
                issues = [i for i in issues if not i[0].startswith("a pasted paper is hanging")]
                issues.append((
                    "a loose paper is lying inside the page and may cover the writing.",
                    "remove it, scan the page, then scan the paper separately."
                ))
        except Exception as e:
            print("centre position error:", e)
        if any(i[0].startswith("a stapled sheet") for i in issues):
            issues = [i for i in issues if not i[0].startswith(
                ("a pasted paper is hanging", "a loose paper is lying",
                 "a photo or paper is stuck", "pages of different sizes", "the page is torn"))]
        if any(i[0].startswith("your finger") for i in issues):
            issues = [i for i in issues if not i[0].startswith(
                ("a pasted paper is hanging", "a loose paper is lying", "the page is torn"))]
        return issues


    def _ask_retake(self, issues):
        """Asked BEFORE saving.
        OK     = the operator will fix the page -> nothing is saved, he retakes.
        Cancel = he ignores the warning -> the page is saved as it is.
        Returns True when the capture must be dropped."""
        if not issues:
            return False
        self.timer.stop()                      # no live frames / auto-capture while it is open
        try:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("FORMO SCANNER")
            box.setText("\n\n".join(f"Problem: {p}\nSolution: {s}" for p, s in issues))
            box.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(QMessageBox.StandardButton.Ok)
            box.button(QMessageBox.StandardButton.Ok).setText("OK - retake (do not save)")
            box.button(QMessageBox.StandardButton.Cancel).setText("Ignore - save anyway")
            retake = box.exec() == QMessageBox.StandardButton.Ok
        finally:
            self.auto.reset()
            self.timer.start(33)
        return retake

    def _darkness_note(self):
        """Show the darkness actually used, so a wrong/unsaved setting is obvious."""
        cfg = proc.CONFIG
        m = self.mode_index()
        if m == proc.MENTOR:
            return f"  [text darkness {cfg.mentor_gamma:.2f}]"
        if m == proc.ORIGINAL and cfg.original_ink_enabled:
            return f"  [text darkness {cfg.gamma:.2f}]"
        return ""

    def add_thumbs(self, paths, imgs):
        for p, im in zip(paths, imgs):
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            h, w = im.shape[:2]
            s = 130.0 / h
            th = cv2.resize(im, (max(1, int(w * s)), 130), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(th, cv2.COLOR_BGR2RGB)
            q = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                       QImage.Format.Format_RGB888).copy()
            item = QListWidgetItem(QIcon(QPixmap.fromImage(q)), Path(p).name)
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            self.thumbs.addItem(item)
            self.thumbs.scrollToItem(item)

    def undo(self):
        if self.exporting:
            self.say("A searchable PDF is being made - wait until it finishes.")
            return
        removed = self.session.undo()
        if not removed:
            self.say("Nothing to undo")
            return
        gone = {Path(p).name for p in removed}
        for i in reversed(range(self.thumbs.count())):
            if self.thumbs.item(i).text() in gone:
                self.thumbs.takeItem(i)
        self.say("Deleted " + ", ".join(sorted(gone)))
        self.update_controls()

    def export(self):
        """Export PDF: asks every time - normal PDF or searchable (OCR). See export_flow.py."""
        export_flow.run(self)

    def next_image(self):
        if self.src is None or self.live:
            self.say("'Next test image' only works in test folder mode.")
            return
        self.src.advance()
        if not self.manual:
            self.corners = None
        self.lbl_src.setText(self.src.info)

    def open_folder(self):
        d = Path(self.session.dir)
        if not d.exists():
            d = self.out_root
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def open_page(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def new_session(self):
        if self.exporting:
            self.say("A searchable PDF is being made - wait until it finishes.")
            return
        if self.session.page_count and QMessageBox.question(
                self, "New session",
                "Start a new session? The pages saved so far stay in their folder.") \
                != QMessageBox.StandardButton.Yes:
            return
        self.session = Session(self.out_root)
        self.thumbs.clear()
        self.auto.reset()
        self.auto.enabled = self.live and self.chk_auto.isChecked()
        self.update_controls()
        self.say("New session started")

    def choose_save_folder(self):
        """Let the user pick where scans are saved. The choice is remembered."""
        if self.exporting:
            self.say("A searchable PDF is being made - wait until it finishes.")
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Choose where scans are saved", str(self.out_root))
        if not folder:
            return
        new_root = Path(folder)
        try:
            new_root.mkdir(parents=True, exist_ok=True)
            probe = new_root / ".write_test"          # check that we can write there
            probe.write_text("ok")
            probe.unlink()
        except Exception as e:
            QMessageBox.warning(self, "Cannot use this folder", str(e))
            return
        self.out_root = new_root
        self.settings.setValue("out_root", str(new_root))
        self.session = Session(self.out_root)         # new session in the new place
        self.thumbs.clear()
        self.auto.reset()
        self.auto.enabled = self.live and self.chk_auto.isChecked()
        self.update_controls()
        self.say(f"Scans will be saved in: {self.out_root}", 10000)

    def closeEvent(self, e):
        self.timer.stop()
        if self.src is not None:
            self.src.close()
        super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser(description=APP_NAME + " desktop app")
    ap.add_argument("--camera", type=int, help="connect to this camera number at start")
    ap.add_argument("--url", help="connect to this phone/IP camera stream at start")
    ap.add_argument("--folder", help="open this test image folder at start")
    args = ap.parse_args()

    if sys.platform.startswith("win"):
        try:  # lets Windows show our icon on the taskbar instead of Python's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Formo.Scanner.1")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QIcon(resource_path("formo.ico")))
    apply_theme(app)
    win = MainWindow()
    if win.is_small_screen():
        win.showMaximized()      # small laptop screens: use all the space, buttons always fit
    else:
        win.show()
    if args.url:
        win.ed_url.setText(args.url)
        win.connect_url()
    elif args.camera is not None:
        win.open_source(lambda: Camera(args.camera))
    elif args.folder:
        win.open_source(lambda: FolderSource(args.folder))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()