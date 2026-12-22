"""Adds the "tied paper" tick box to gui.py. Run once, in the same folder:  python add_tied_box.py"""
import shutil
from pathlib import Path

BOX = '''        self.chk_tied = QCheckBox("This page has a tied paper")
        style_check(self.chk_tied, C["g_scan"])
        self.chk_tied.toggled.connect(self.tied_reminder)
        v.addWidget(self.chk_tied)
'''

METHOD = '''    def tied_reminder(self, on):
        if on:
            text = ("Untie the thread.\\nScan the page, then scan the paper separately.\\n"
                    "Untick this box when both are done.")
        else:
            text = "Tie the paper back to the register now."
        QMessageBox.information(self, APP_NAME, text)

'''

path = Path(__file__).resolve().parent / "gui.py"
code = path.read_text(encoding="utf-8")
marks = ["        panel.addWidget(g_warn)", "    def capture(self, auto=False):"]

if "chk_tied" in code:
    print("The tick box is already in gui.py. Nothing changed.")
elif any(code.count(m) != 1 for m in marks):
    print("gui.py looks different from expected. Nothing changed.")
else:
    shutil.copy(path, path.with_name("gui_backup.py"))
    code = code.replace(marks[0], BOX + marks[0]).replace(marks[1], METHOD + marks[1])
    path.write_text(code, encoding="utf-8")
    print("Done. Your old file is saved as gui_backup.py")
