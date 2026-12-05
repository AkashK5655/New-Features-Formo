FORMO enhancement update: how to put it in
==========================================

NEW FILES (copy into D:\New-Features-Formo, next to gui.py)
  enhance_config.py   all settings, limits, presets, load/save (JSON)
  settings_dialog.py  the "Enhancement settings" window with live preview
  cer_test.py         OCR error-rate test (calibration check)

REPLACED FILE
  processor.py        full replacement. Same function names and arguments, so
                      gui.py and main.py keep working.

UPDATED FILE
  requirements.txt    (PySide6 listed; doxapy is NOT needed, Wolf/Sauvola are
                      written in OpenCV/NumPy)

gui.py: ONLY 3 SMALL EDITS (your newest gui.py was not available to me, so I did
not rewrite it; these edits cannot overwrite anything)

  1) With the other imports at the top:

        from settings_dialog import EnhancementSettingsDialog

  2) In _build_ui(), in the "2  Scanning" group, right after the line
     v.addWidget(self.cmb_mode) add:

        self.btn_enh = QPushButton("Enhancement settings...")
        self.btn_enh.setToolTip("Tune shadows, ink darkness, sharpening and B&W")
        self.btn_enh.clicked.connect(self.open_enh_settings)
        style_button(self.btn_enh, C["steel"])
        v.addWidget(self.btn_enh)

  3) Add this method inside class MainWindow (for example above def capture):

        def open_enh_settings(self):
            sample = None
            frame = self.src.read() if self.src is not None else None
            if frame is not None:
                sample = (proc.warp_page(frame, self.corners)
                          if self.corners is not None else frame)
            EnhancementSettingsDialog(self, sample_bgr=sample,
                                      mode=self.mode_index()).exec()

How it works
  * Settings are saved to  ~/.formo_scanner/enhance_config.json  and load at start.
  * "Save" applies them to the very next capture (no restart).
  * No settings file = the recommended defaults.

Calibrating (what your mentor asked for)
  1. Open Enhancement settings, load a real page photo, change ONE setting at a time.
  2. Use "Zoom in" to check letters keep their shape.
  3. "Save copy as..." for each candidate (strong.json, gentle.json ...).
  4. python cer_test.py pages refs --lang eng+hin --configs strong.json gentle.json
  5. Keep the settings with the lowest mean CER.
