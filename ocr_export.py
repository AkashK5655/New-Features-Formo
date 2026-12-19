"""Searchable-PDF helper for FORMO Scanner (used by pdf_exporter.export_pdf).

Each page picture is put into the PDF exactly as saved (lossless, via img2pdf).
Tesseract reads the page and gives only an INVISIBLE text layer, which is laid
on top of the picture. The picture itself is never changed.

Needs (free, open source):
  pip install pytesseract pypdf
  Tesseract OCR for Windows, installed in C:\\Program Files\\Tesseract-OCR
  (tick Hindi in the installer if you want Hindi).
Tesseract is made for printed text. On handwriting the hidden text is unreliable.
"""
import io
import shutil
from pathlib import Path

import img2pdf
from PIL import Image


class OcrError(Exception):
    """Something needed for OCR is missing or failed. The message is shown to the user."""


class OcrCancelled(OcrError):
    """The user pressed Cancel."""


_WIN_PATHS = (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")


def _tess():
    """Return the pytesseract module, pointed at tesseract.exe."""
    import pytesseract                       # ImportError is handled by pdf_exporter.ocr_ready
    if shutil.which("tesseract") is None:
        for p in _WIN_PATHS:
            if Path(p).exists():
                pytesseract.pytesseract.tesseract_cmd = p
                break
        else:
            raise OcrError("Tesseract OCR is not installed (or not found). Install the free "
                           "Tesseract for Windows in C:\\Program Files\\Tesseract-OCR, "
                           "then try again.")
    return pytesseract


def check_language(lang="eng"):
    """Raise OcrError if Tesseract or one of the languages (for example eng+hin) is missing."""
    pt = _tess()
    try:
        installed = set(pt.get_languages(config=""))
    except Exception as e:
        raise OcrError(f"Tesseract could not be started: {e}")
    missing = [x for x in lang.split("+") if x and x not in installed]
    if missing:
        raise OcrError("Tesseract language data is missing for: " + ", ".join(missing) +
                       ". Run the Tesseract installer again and tick that language.")


def pages_to_searchable_pdf(files, out_path, lang="eng", dpi=300, progress=None, cancel=None):
    """Write one PDF: every page picture plus an invisible text layer.

    progress(done, total) is called before each page and once at the end.
    cancel() returning True stops after the current page (OcrCancelled is raised).
    """
    import pypdf
    from pypdf import Transformation

    pt = _tess()
    check_language(lang)
    layout = img2pdf.get_fixed_dpi_layout_fun((dpi, dpi))
    writer = pypdf.PdfWriter()
    total = len(files)

    for i, f in enumerate(files):
        if cancel and cancel():
            raise OcrCancelled("Cancelled.")
        if progress:
            progress(i, total)

        # 1) the page picture, embedded without re-compressing
        img_pdf = img2pdf.convert(str(f), layout_fun=layout)
        page = pypdf.PdfReader(io.BytesIO(img_pdf)).pages[0]

        # 2) the invisible text layer from Tesseract
        with Image.open(f) as im:
            rgb = im.convert("RGB")
        try:
            text_pdf = pt.image_to_pdf_or_hocr(rgb, lang=lang, extension="pdf",
                                               config="--psm 3 -c textonly_pdf=1")
        except Exception as e:
            raise OcrError(f"OCR failed on {Path(f).name}: {e}")
        tpage = pypdf.PdfReader(io.BytesIO(text_pdf)).pages[0]

        # 3) lay the text over the picture, scaled to the picture's page size
        sx = float(page.mediabox.width) / max(float(tpage.mediabox.width), 1e-6)
        sy = float(page.mediabox.height) / max(float(tpage.mediabox.height), 1e-6)
        page.merge_transformed_page(tpage, Transformation().scale(sx, sy))
        writer.add_page(page)

    if cancel and cancel():
        raise OcrCancelled("Cancelled.")
    with open(out_path, "wb") as fh:
        writer.write(fh)
    if progress:
        progress(total, total)
    return out_path