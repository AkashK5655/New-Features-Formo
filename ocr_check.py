"""OCR check for the Clean-up settings window (free, open source: Tesseract).

It only READS a picture and gives back text. It never changes a saved page.

One-time setup on Windows:
  1. pip install pytesseract                (in the VS Code terminal, with (.venv))
  2. Install Tesseract OCR for Windows (free). The usual place is
     C:\\Program Files\\Tesseract-OCR\\tesseract.exe  (found automatically).
  3. For Hindi, tick "Hindi" in the installer's language list.

Note: Tesseract is built for printed text. On handwriting it makes many
mistakes, so use it mainly to COMPARE Before and After on the same page.
"""
import os
import re
import shutil
from collections import Counter

import cv2

_WIN_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


class OcrUnavailable(Exception):
    """OCR cannot run (not installed, or a language file is missing). The text
    of the exception is written for the person using the app."""


def _engine():
    try:
        import pytesseract
    except ImportError:
        raise OcrUnavailable(
            "The pytesseract package is not installed.\n\n"
            "In the VS Code terminal (it shows (.venv)) run:\n"
            "    pip install pytesseract\n\n"
            "Then restart Formo.")
    if shutil.which("tesseract") is None:
        for p in _WIN_PATHS:
            if os.path.exists(p):
                pytesseract.pytesseract.tesseract_cmd = p
                break
        else:
            raise OcrUnavailable(
                "Tesseract OCR is not installed (or not found).\n\n"
                "Install the free Tesseract for Windows, then restart Formo. "
                "The usual folder is C:\\Program Files\\Tesseract-OCR")
    return pytesseract


def run_ocr(bgr, lang="eng"):
    """Return (text, mean_confidence_0_to_100, word_count) for a picture."""
    pt = _engine()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr
    try:
        d = pt.image_to_data(rgb, lang=lang, output_type=pt.Output.DICT)
    except pt.TesseractNotFoundError:
        raise OcrUnavailable("Tesseract OCR was not found. Check that it is installed.")
    except pt.TesseractError as e:
        raise OcrUnavailable(
            f"Tesseract could not run with language '{lang}'.\n\n"
            f"Check that the language data is installed.\n\nDetails: {e}")

    lines, order = {}, []
    confs = []
    for i, word in enumerate(d["text"]):
        word = word.strip()
        if not word:
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        if key not in lines:
            lines[key] = []
            order.append(key)
        lines[key].append(word)
        try:
            c = float(d["conf"][i])
        except (TypeError, ValueError):
            c = -1.0
        if c >= 0:
            confs.append(c)
    text = "\n".join(" ".join(lines[k]) for k in order)
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return text, mean_conf, len(confs)


def number_differences(text_a, text_b):
    """Numbers (runs of digits) found only in A, and only in B.

    Used to spot a digit that OCR reads differently after enhancement.
    Returns (only_in_a, only_in_b) as sorted lists.
    """
    a = Counter(re.findall(r"\d+", text_a))
    b = Counter(re.findall(r"\d+", text_b))
    return sorted((a - b).elements()), sorted((b - a).elements())
