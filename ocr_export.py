"""Searchable PDF (OCR) for FORMO Scanner. No Qt needed.

Uses the Tesseract program (not only pytesseract). Each page is read, then the
pages are joined into one PDF where the page picture is visible and the
recognised text is invisible but searchable and copyable.

Use from the app:
    import ocr_export
    ocr_export.pages_to_searchable_pdf(list_of_bgr_images_or_paths, "out.pdf",
                                       lang="eng", progress=lambda i, n: ...)

Or from the command line:
    python ocr_export.py pages_folder out.pdf --lang eng
    python ocr_export.py pages_folder out.pdf --lang hin+eng

Needs:  Tesseract installed (with language data), pip install pytesseract pypdf
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

WIN_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class OcrError(RuntimeError):
    pass


def find_tesseract() -> str:
    """Full path of tesseract, from PATH or the usual Windows folder."""
    exe = shutil.which("tesseract")
    if exe:
        return exe
    if os.path.exists(WIN_DEFAULT):
        return WIN_DEFAULT
    raise OcrError("Tesseract was not found. Install it and add "
                   r"C:\Program Files\Tesseract-OCR to PATH.")


def available_languages() -> list[str]:
    out = subprocess.run([find_tesseract(), "--list-langs"], capture_output=True,
                         text=True)
    langs = [l.strip() for l in out.stdout.splitlines()[1:] if l.strip()]
    return [l for l in langs if l != "osd"]


def check_language(lang: str) -> None:
    have = set(available_languages())
    missing = [l for l in lang.split("+") if l not in have]
    if missing:
        raise OcrError("Language data missing: " + ", ".join(missing) +
                       ". Put the .traineddata file(s) in the tessdata folder "
                       "(for example C:\\Program Files\\Tesseract-OCR\\tessdata).")


def _to_bgr(img):
    if isinstance(img, (str, Path)):
        data = np.fromfile(str(img), np.uint8)
        arr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if arr is None:
            raise OcrError(f"Cannot read image: {img}")
        return arr
    return img


def estimate_dpi(img, page_long_edge_in: float = 11.69) -> int:
    """Pixels per inch, from the picture size and the page size (A4 by default).

    This sets the page size inside the PDF. A3 pages: pass 16.54.
    """
    return int(min(max(round(max(img.shape[:2]) / page_long_edge_in), 72), 600))


def page_to_pdf_bytes(img, lang="eng", dpi=None, psm=3, jpeg_quality=88) -> bytes:
    """OCR one page picture; returns a one-page searchable PDF (bytes)."""
    img = _to_bgr(img)
    dpi = dpi or estimate_dpi(img)
    exe = find_tesseract()
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "page.jpg")
        # write with DPI so the PDF page has a sensible size
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise OcrError("Could not encode the page.")
        from PIL import Image
        Image.open(io.BytesIO(buf.tobytes())).save(src, dpi=(dpi, dpi),
                                                   quality=jpeg_quality)
        base = os.path.join(tmp, "out")
        cmd = [exe, src, base, "-l", lang, "--dpi", str(dpi),
               "--psm", str(psm), "pdf"]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # no black window on Windows
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=flags)
        pdf = base + ".pdf"
        if r.returncode != 0 or not os.path.exists(pdf):
            raise OcrError("Tesseract failed: " + (r.stderr or r.stdout).strip()[-300:])
        with open(pdf, "rb") as f:
            return f.read()


def page_text(img, lang="eng", psm=3) -> str:
    """Plain text of one page."""
    img = _to_bgr(img)
    exe = find_tesseract()
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "page.png")
        cv2.imwrite(src, img)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run([exe, src, "stdout", "-l", lang, "--psm", str(psm)],
                           capture_output=True, text=True, encoding="utf-8",
                           creationflags=flags)
        if r.returncode != 0:
            raise OcrError("Tesseract failed: " + r.stderr.strip()[-300:])
        return r.stdout


def pages_to_searchable_pdf(images, out_path, lang="eng", dpi=None, psm=3,
                            progress=None, cancel=None, page_long_edge_in=11.69):
    """OCR every page and write ONE searchable PDF. Returns the output path.

    images    : list of BGR arrays or image file paths, in page order
    progress  : optional function(done, total) for a progress bar
    cancel    : optional function() -> True to stop (partial result is not saved)
    """
    from pypdf import PdfWriter, PdfReader
    check_language(lang)
    images = list(images)
    if not images:
        raise OcrError("No pages to read.")
    writer = PdfWriter()
    for i, im in enumerate(images, 1):
        if cancel and cancel():
            raise OcrError("Cancelled.")
        arr = _to_bgr(im)
        d = dpi or estimate_dpi(arr, page_long_edge_in)
        data = page_to_pdf_bytes(arr, lang=lang, dpi=d, psm=psm)
        for p in PdfReader(io.BytesIO(data)).pages:
            writer.add_page(p)
        if progress:
            progress(i, len(images))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".part")
    with open(tmp_out, "wb") as f:
        writer.write(f)
    tmp_out.replace(out_path)               # never leaves a half-written PDF
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Make a searchable PDF from page images")
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--psm", type=int, default=3)
    ap.add_argument("--page-long-edge", type=float, default=11.69,
                    help="inches: A4 11.69, A3 16.54")
    a = ap.parse_args()
    files = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit("No images in that folder.")
    try:
        out = pages_to_searchable_pdf(
            files, a.out, a.lang, psm=a.psm, page_long_edge_in=a.page_long_edge,
            progress=lambda i, n: print(f"  page {i}/{n}", flush=True))
    except OcrError as e:
        sys.exit(f"OCR error: {e}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
