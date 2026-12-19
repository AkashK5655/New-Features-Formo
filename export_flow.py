"""What happens when you click Export PDF.

Every time, a small window asks:
    ( ) Normal PDF (fast, pictures only)
    ( ) Searchable PDF (OCR, slower)      + language
OCR runs only for this export, in the background, with a progress window and a
Cancel button. Pages are never OCR'd while you capture.

Uses pdf_exporter.export_pdf() and pdf_exporter.ocr_ready(). The normal PDF is
exactly what Export PDF made before.
"""
import importlib.util
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox,
                               QProgressDialog, QPushButton, QRadioButton, QVBoxLayout)

from pdf_exporter import export_pdf, ocr_ready

LANGS = [("English", "eng"), ("Hindi", "hin"), ("English + Hindi", "eng+hin")]


class ExportChoiceDialog(QDialog):
    """Asks: normal PDF or searchable (OCR) PDF."""

    def __init__(self, parent, last_ocr=False, last_lang="eng"):
        super().__init__(parent)
        self.setWindowTitle("Export PDF")
        self.setMinimumWidth(460)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("What kind of PDF do you want?"))

        self.rb_normal = QRadioButton("Normal PDF  (fast, pictures only)")
        self.rb_ocr = QRadioButton("Searchable PDF  (OCR, slower)")
        self.rb_ocr.setChecked(bool(last_ocr))
        self.rb_normal.setChecked(not last_ocr)
        root.addWidget(self.rb_normal)
        root.addWidget(self.rb_ocr)

        row = QHBoxLayout()
        row.addSpacing(24)
        row.addWidget(QLabel("OCR language"))
        self.cmb_lang = QComboBox()
        for name, code in LANGS:
            self.cmb_lang.addItem(name, code)
        i = self.cmb_lang.findData(last_lang)
        self.cmb_lang.setCurrentIndex(i if i >= 0 else 0)
        row.addWidget(self.cmb_lang, 1)
        root.addLayout(row)

        note = QLabel("OCR adds an invisible text layer so the PDF can be searched. "
                      "The page pictures are not changed. It can take several minutes "
                      "for a long book. Tesseract is made for printed text, so on "
                      "handwriting the search text is unreliable.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#7A7F9E; font-size:12px;")
        root.addWidget(note)

        btns = QHBoxLayout()
        btns.addStretch(1)
        b_cancel = QPushButton("Cancel")
        b_cancel.clicked.connect(self.reject)
        b_go = QPushButton("Export")
        b_go.setDefault(True)
        b_go.clicked.connect(self.accept)
        btns.addWidget(b_cancel)
        btns.addWidget(b_go)
        root.addLayout(btns)

        self.rb_ocr.toggled.connect(self.cmb_lang.setEnabled)
        self.cmb_lang.setEnabled(self.rb_ocr.isChecked())

    def wants_ocr(self):
        return self.rb_ocr.isChecked()

    def lang(self):
        return self.cmb_lang.currentData() or "eng"


class _Signals(QObject):
    progress = Signal(int, int)
    done = Signal(object)


def run(win):
    """Called by the Export PDF button (and the P key)."""
    if getattr(win, "exporting", False):
        win.say("A PDF export is already running.")
        return
    if win.session.page_count == 0:
        win.say("No pages yet - capture at least one page first.")
        return

    dlg = ExportChoiceDialog(win,
                             win.settings.value("export_ocr", False, bool),
                             win.settings.value("export_lang", "eng", str))
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return
    ocr, lang = dlg.wants_ocr(), dlg.lang()
    win.settings.setValue("export_ocr", ocr)
    win.settings.setValue("export_lang", lang)

    if not ocr:
        _normal(win)
        return

    if importlib.util.find_spec("ocr_export") is None:
        reason = ("ocr_export.py was not found in the Formo folder, so a searchable "
                  "PDF cannot be made yet.")
    else:
        ok, reason = ocr_ready(lang)
        if ok:
            _ocr(win, lang)
            return
    box = QMessageBox(win)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Searchable PDF not available")
    box.setText("A searchable PDF cannot be made right now.")
    box.setInformativeText(reason)
    b_normal = box.addButton("Make a normal PDF instead", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    if box.clickedButton() is b_normal:
        _normal(win)


def _normal(win):
    try:
        path, n = export_pdf(win.session.dir)
    except Exception as e:
        QMessageBox.warning(win, "PDF export failed", str(e))
        return
    _show_done(win, path, n, searchable=False)


def _show_done(win, path, n, searchable):
    kind = "Searchable PDF" if searchable else "PDF"
    win.say(f"{kind} with {n} pages saved: {path}", 10000)
    box = QMessageBox(win)
    box.setWindowTitle("PDF saved")
    box.setText(f"{kind} with {n} pages saved:\n{path}")
    box.setStandardButtons(QMessageBox.StandardButton.Open | QMessageBox.StandardButton.Ok)
    if box.exec() == QMessageBox.StandardButton.Open:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def _ocr(win, lang):
    session_dir = Path(win.session.dir)
    out_path = session_dir / f"{session_dir.name}_searchable.pdf"   # never overwrites the normal PDF
    state = {"cancel": False, "finished": False}
    sig = _Signals()
    win._export_signals = sig                      # keep alive while the thread runs

    win.exporting = True
    win.timer.stop()                               # no preview or auto-capture while exporting
    win.auto.reset()

    prog = QProgressDialog("Reading pages with OCR...", "Cancel", 0, 0, win)
    prog.setWindowTitle("Making searchable PDF")
    prog.setWindowModality(Qt.WindowModality.WindowModal)
    prog.setMinimumDuration(0)
    prog.setAutoClose(False)
    prog.setAutoReset(False)
    prog.setMinimumWidth(380)

    def on_cancel():
        if not state["finished"]:
            state["cancel"] = True
            prog.setLabelText("Cancelling... finishing the current page.")
    prog.canceled.connect(on_cancel)

    def on_progress(done, total):
        if state["finished"]:
            return
        prog.setMaximum(max(1, total))
        prog.setValue(min(done, total))
        if not state["cancel"]:
            prog.setLabelText(f"Reading page {min(done + 1, total)} of {total}...")
    sig.progress.connect(on_progress)

    def on_done(result):
        state["finished"] = True
        try:
            prog.canceled.disconnect(on_cancel)
        except Exception:
            pass
        prog.close()
        win.exporting = False
        win.auto.reset()
        win.timer.start(33)
        win.update_controls()
        kind, val = result
        if state["cancel"]:
            _remove(out_path)
            win.say("Searchable PDF cancelled. No PDF was made.", 8000)
            return
        if kind == "ok":
            path, n = val
            _show_done(win, path, n, searchable=True)
            return
        _remove(out_path)
        ask = QMessageBox.question(
            win, "Searchable PDF failed",
            f"The OCR export failed:\n\n{val}\n\nMake a normal PDF instead?")
        if ask == QMessageBox.StandardButton.Yes:
            _normal(win)
    sig.done.connect(on_done)

    def job():                                     # background thread: no widgets here
        try:
            r = export_pdf(session_dir, out_path=out_path, ocr=True, lang=lang,
                           progress=lambda d, t: sig.progress.emit(int(d), int(t)),
                           cancel=lambda: state["cancel"])
            sig.done.emit(("ok", r))
        except Exception as e:
            sig.done.emit(("error", e))

    prog.show()
    win.say("Making searchable PDF... this can take several minutes.", 15000)
    threading.Thread(target=job, daemon=True).start()


def _remove(path):
    try:
        Path(path).unlink()
    except Exception:
        pass
