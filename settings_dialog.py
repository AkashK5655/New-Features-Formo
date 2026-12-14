"""Enhancement settings dialog: change every enhancement number and see the
result next to the original before saving.

Open it from gui.py (see the 3-step patch in README_INTEGRATION.txt):

    EnhancementSettingsDialog(self, sample_bgr=page_image, mode=self.mode_index()).exec()

Calibrating: load a real page (a flattened page photo works best), move one
setting at a time and watch the right-hand picture. Tick "Zoom in" to judge
stroke thickness at full size. "Save copy as..." writes the settings to a JSON
file that cer_test.py can compare on your real pages.

"Calibrate lighting" measures a photo of a plain white sheet and sets
Maximum shadow lift and White paper for you (see calibrate.py).
"""
import copy
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                               QVBoxLayout, QWidget)

import calibrate
import enhance_config as ecfg
import processor as proc

PREVIEW_LONG_EDGE = 1800     # sample is shrunk to this for a quick preview
ZOOM_W, ZOOM_H = 700, 520    # size of the "zoom in" crop (pixels)


def _pixmap(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 \
        else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    q = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(q)


class EnhancementSettingsDialog(QDialog):
    def __init__(self, parent=None, sample_bgr=None, mode=proc.ENHANCED):
        super().__init__(parent)
        self.setWindowTitle("Enhancement settings")
        self._fit_to_screen()
        self.cfg = copy.deepcopy(proc.CONFIG)
        self._widgets = {}
        self._loading = False
        self._sample = None
        self._before = None
        self._after = None

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)          # wait until the user stops moving
        self._timer.timeout.connect(self._render)

        root = QHBoxLayout(self)
        root.addWidget(self._build_controls(), 0)
        root.addLayout(self._build_preview(mode), 1)

        self._set_controls(self.cfg)
        if sample_bgr is not None:
            self._set_sample(sample_bgr)
        else:
            self.lbl_status.setText("Load a sample page to see a preview.")

    def _fit_to_screen(self):
        """Open at most 1300x800, and never bigger than the usable screen
        (so Save is not hidden behind the Windows taskbar)."""
        w, h = 1300, 800
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(w, int(avail.width() * 0.92))
            h = min(h, int(avail.height() * 0.88))
        self.resize(w, h)

    # ----------------------------------------------------------- layout ----
    def _build_controls(self):
        host = QWidget()
        col = QVBoxLayout(host)

        top = QHBoxLayout()
        top.addWidget(QLabel("Preset"))
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItems(list(ecfg.PRESETS))
        self.cmb_preset.setCurrentIndex(-1)
        self.cmb_preset.setPlaceholderText("choose...")
        self.cmb_preset.activated.connect(self._on_preset)
        top.addWidget(self.cmb_preset, 1)
        col.addLayout(top)

        b_cal = QPushButton("Calibrate lighting (blank page)...")
        b_cal.setToolTip("Choose a photo of one plain white sheet filling the "
                         "frame. Sets Maximum shadow lift and White paper.")
        b_cal.clicked.connect(self._calibrate)
        col.addWidget(b_cal)

        groups = {}
        for key, kind, group, label, tip, lo, hi, step, extra in ecfg.FIELDS:
            if group not in groups:
                box = QGroupBox(group)
                groups[group] = QFormLayout(box)
                col.addWidget(box)
            w = self._make_widget(key, kind, lo, hi, step, extra)
            w.setToolTip(tip)
            lab = QLabel(label)
            lab.setToolTip(tip)
            groups[group].addRow(lab, w)
            self._widgets[key] = (kind, w)

        if not proc.deep_available():
            kind, w = self._widgets["deep_enabled"]
            w.setEnabled(False)
            w.setToolTip("rapid-undistorted is not installed. Install it in a "
                         "separate environment to try this.")
        col.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(host)
        scroll.setFixedWidth(430)
        return scroll

    def _make_widget(self, key, kind, lo, hi, step, extra):
        if kind == "float":
            w = QDoubleSpinBox()
            w.setDecimals(extra)
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.valueChanged.connect(self._changed)
        elif kind == "int":
            w = QSpinBox()
            w.setRange(int(lo), int(hi))
            w.setSingleStep(int(step))
            w.valueChanged.connect(self._changed)
        elif kind == "bool":
            w = QCheckBox()
            w.toggled.connect(self._changed)
        else:  # choice
            w = QComboBox()
            w.addItems(extra)
            w.currentIndexChanged.connect(self._changed)
        return w

    def _build_preview(self, mode):
        col = QVBoxLayout()
        bar = QHBoxLayout()
        self.btn_load = QPushButton("Load sample page...")
        self.btn_load.clicked.connect(self._load_sample)
        bar.addWidget(self.btn_load)
        bar.addWidget(QLabel("Preview mode"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["Original Color", "Enhanced Document", "Clean B&W"])
        self.cmb_mode.setCurrentIndex(mode)
        self.cmb_mode.currentIndexChanged.connect(self._schedule)
        bar.addWidget(self.cmb_mode)
        self.chk_zoom = QCheckBox("Zoom in (centre, full size)")
        self.chk_zoom.toggled.connect(self._schedule)
        bar.addWidget(self.chk_zoom)
        bar.addStretch(1)
        col.addLayout(bar)

        pics = QHBoxLayout()
        self.lbl_before = self._pic_label("Before (original)")
        self.lbl_after = self._pic_label("After (these settings)")
        for lab in (self.lbl_before, self.lbl_after):
            pics.addWidget(lab, 1)
        col.addLayout(pics, 1)

        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        col.addWidget(self.lbl_status)

        btns = QHBoxLayout()
        b_reset = QPushButton("Reset to defaults")
        b_reset.clicked.connect(self._reset)
        b_copy = QPushButton("Save copy as...")
        b_copy.setToolTip("Save these settings to a file (for cer_test.py)")
        b_copy.clicked.connect(self._save_copy)
        b_cancel = QPushButton("Cancel")
        b_cancel.clicked.connect(self.reject)
        b_save = QPushButton("Save")
        b_save.setDefault(True)
        b_save.clicked.connect(self._save)
        btns.addWidget(b_reset)
        btns.addWidget(b_copy)
        btns.addStretch(1)
        btns.addWidget(b_cancel)
        btns.addWidget(b_save)
        col.addLayout(btns)
        return col

    @staticmethod
    def _pic_label(text):
        lab = QLabel(text)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lab.setMinimumSize(200, 200)
        lab.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        lab.setStyleSheet("border:1px solid #999;")
        return lab

    # ------------------------------------------------------ values <-> UI --
    def _set_controls(self, cfg):
        self._loading = True
        for key, (kind, w) in self._widgets.items():
            v = getattr(cfg, key)
            if kind in ("float", "int"):
                w.setValue(v)
            elif kind == "bool":
                w.setChecked(bool(v))
            else:
                w.setCurrentText(str(v))
        self._loading = False

    def _read_controls(self):
        for key, (kind, w) in self._widgets.items():
            if kind in ("float", "int"):
                setattr(self.cfg, key, w.value())
            elif kind == "bool":
                setattr(self.cfg, key, w.isChecked())
            else:
                setattr(self.cfg, key, w.currentText())
        ecfg.clamp(self.cfg)

    def _changed(self, *_):
        if self._loading:
            return
        self._read_controls()
        self._schedule()

    def _schedule(self, *_):
        self._timer.start()

    def _on_preset(self, index):
        name = self.cmb_preset.itemText(index)
        self.cfg = ecfg.preset(name)
        self._set_controls(self.cfg)
        self._schedule()

    def _reset(self):
        self.cfg = ecfg.EnhanceConfig()
        self._set_controls(self.cfg)
        self.cmb_preset.setCurrentIndex(-1)
        self._schedule()

    # -------------------------------------------------------- calibration --
    def _calibrate(self):
        """Measure a photo of a plain white sheet and set shadow lift / white paper."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a photo of a plain white page", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)")
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, "Cannot open", "That image could not be read.")
            return
        try:
            m, changes, warnings = calibrate.calibrate_from_image(img)
        except Exception as e:
            QMessageBox.warning(self, "Calibration failed", str(e))
            return
        self._read_controls()
        for k, v in changes.items():
            setattr(self.cfg, k, v)
        ecfg.clamp(self.cfg)
        self._set_controls(self.cfg)
        self.cmb_preset.setCurrentIndex(-1)
        self._schedule()
        msg = (f"Calibrated: shadow lift {self.cfg.max_gain:.2f}, "
               f"white paper {'on' if self.cfg.white_background else 'off'} "
               f"(unevenness {m['unevenness'] * 100:.0f}%, "
               f"tint {m['tint'] * 100:.0f}%).")
        if warnings:
            msg += " Warning: " + " ".join(warnings)
        self.lbl_status.setText(msg)
        if warnings:
            QMessageBox.information(self, "Lighting check", "\n\n".join(warnings))

    # ---------------------------------------------------------- preview ----
    def _load_sample(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a sample page", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)")
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, "Cannot open", "That image could not be read.")
            return
        self._set_sample(img)

    def _set_sample(self, bgr):
        s = PREVIEW_LONG_EDGE / float(max(bgr.shape[:2]))
        if s < 1.0:
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        self._sample = bgr
        self._render()

    def _render(self):
        if self._sample is None:
            return
        cfg = ecfg.clamp(copy.deepcopy(self.cfg))
        mode = (proc.ORIGINAL, proc.ENHANCED, proc.BW)[self.cmb_mode.currentIndex()]
        t0 = time.time()
        try:
            after = proc.enhance(self._sample, mode, cfg)
        except Exception as e:
            self.lbl_status.setText(f"Preview failed: {e}")
            return
        before = self._sample
        if self.chk_zoom.isChecked():
            before, after = self._crop(before), self._crop(after)
        self._before, self._after = before, after
        self._show()
        self.lbl_status.setText(
            f"Preview of {self._sample.shape[1]}x{self._sample.shape[0]} px "
            f"took {(time.time() - t0) * 1000:.0f} ms. "
            "Real pages are larger, so sharpen detail size and B&W window "
            "scale automatically.")

    @staticmethod
    def _crop(img):
        h, w = img.shape[:2]
        cw, ch = min(ZOOM_W, w), min(ZOOM_H, h)
        x, y = (w - cw) // 2, (h - ch) // 2
        return img[y:y + ch, x:x + cw]

    def _show(self):
        for lab, img in ((self.lbl_before, self._before), (self.lbl_after, self._after)):
            if img is None:
                continue
            pm = _pixmap(img).scaled(lab.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
            lab.setPixmap(pm)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._show()

    # ------------------------------------------------------------ buttons --
    def _save(self):
        self._read_controls()
        try:
            path = ecfg.save(self.cfg)
        except Exception as e:
            QMessageBox.warning(self, "Could not save", str(e))
            return
        proc.set_config(copy.deepcopy(self.cfg))   # applies to the next capture
        self.accept()
        print(f"Enhancement settings saved: {path}")

    def _save_copy(self):
        self._read_controls()
        path, _ = QFileDialog.getSaveFileName(self, "Save settings copy",
                                              "enhance_candidate.json", "JSON (*.json)")
        if path:
            try:
                ecfg.save(self.cfg, path)
            except Exception as e:
                QMessageBox.warning(self, "Could not save", str(e))