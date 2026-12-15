"""Joins all saved page images of a session into one PDF.

Normal PDF (fast): pictures only.
Searchable PDF (OCR): the same pictures plus an invisible text layer, so the
text can be searched and copied. Needs Tesseract (see ocr_export.py).
"""
from pathlib import Path

import img2pdf

PDF_DPI = 300  # only sets the PDF page size, does not change image quality


def ocr_ready(lang="eng"):
    """(True, "") if searchable PDF can be made, else (False, reason to show)."""
    try:
        import ocr_export
        import pypdf  # noqa: F401
        ocr_export.check_language(lang)
        return True, ""
    except ImportError as e:
        return False, f"Missing Python package: {e.name}. Run: pip install pypdf pytesseract"
    except Exception as e:
        return False, str(e)


def export_pdf(session_dir, out_path=None, ocr=False, lang="eng",
               progress=None, cancel=None):
    """Returns (pdf_path, number_of_pages).

    ocr=True makes a searchable PDF (slower, needs Tesseract). It raises
    ocr_export.OcrError if Tesseract or the language is missing, so the caller
    can show the message or call again with ocr=False.
    progress(done, total) and cancel() are optional, used only with OCR.
    """
    session_dir = Path(session_dir)
    # Sorted by name: Page_001_L, Page_001_R, Page_002_L ... so the order is correct
    files = sorted(session_dir.glob("Page_*.jpg"))
    if not files:
        raise RuntimeError("No pages to export in this session yet.")
    out_path = Path(out_path) if out_path else session_dir / f"{session_dir.name}.pdf"

    if ocr:
        import ocr_export
        ocr_export.pages_to_searchable_pdf(files, out_path, lang=lang, dpi=PDF_DPI,
                                           progress=progress, cancel=cancel)
        return out_path, len(files)

    layout = img2pdf.get_fixed_dpi_layout_fun((PDF_DPI, PDF_DPI))
    with open(out_path, "wb") as f:
        f.write(img2pdf.convert([str(p) for p in files], layout_fun=layout))
    return out_path, len(files)