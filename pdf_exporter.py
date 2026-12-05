"""Joins all saved page images of a session into one PDF."""
from pathlib import Path

import img2pdf

PDF_DPI = 300  # only sets the PDF page size, does not change image quality


def export_pdf(session_dir, out_path=None):
    session_dir = Path(session_dir)
    # Sorted by name: Page_001_L, Page_001_R, Page_002_L ... so the order is correct
    files = sorted(session_dir.glob("Page_*.jpg"))
    if not files:
        raise RuntimeError("No pages to export in this session yet.")
    out_path = Path(out_path) if out_path else session_dir / f"{session_dir.name}.pdf"
    layout = img2pdf.get_fixed_dpi_layout_fun((PDF_DPI, PDF_DPI))
    with open(out_path, "wb") as f:
        f.write(img2pdf.convert([str(p) for p in files], layout_fun=layout))
    return out_path, len(files)