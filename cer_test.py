"""Does the enhancement really help OCR? Measure it (character error rate).

Setup (once):
  1. Pick 5-10 representative PAGE photos (any mix of clean, shadowed, faint).
  2. For each, type the page text into a .txt file with the same name:
         pages/page01.jpg  ->  refs/page01.txt
  3. Install Tesseract and the language data you need (eng, hin ...).

Run:
  python cer_test.py pages refs --lang eng+hin
  python cer_test.py pages refs --configs strong.json gentle.json
  python cer_test.py pages_old_build refs --skip-enhance      # score pages as-is

Variants compared on every page:
  original      the image untouched
  enh:<name>    Enhanced Document with each settings file (default settings if none)
  bw:<name>     Clean B&W with each settings file
  enh+sauvola   Enhanced image, but Tesseract uses its own Sauvola threshold

Lower CER is better. Keep an enhancement step only if it lowers CER.
Handwriting scores badly with any engine, so judge it mostly by eye.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import enhance_config as ecfg
import processor as proc

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def ocr(path, lang, thresholding_method=0, psm=3):
    r = subprocess.run(
        ["tesseract", str(path), "stdout", "-l", lang, "--psm", str(psm),
         "-c", f"thresholding_method={thresholding_method}"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout


def cer(ref, hyp):
    """Levenshtein distance / reference length (spaces normalised)."""
    ref, hyp = " ".join(ref.split()), " ".join(hyp.split())
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(1, len(ref))


def read_img(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def with_border(img, px=10):
    """Tesseract likes a small white border."""
    v = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.copyMakeBorder(img, px, px, px, px, cv2.BORDER_CONSTANT, value=v)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("pages")
    ap.add_argument("refs")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--configs", nargs="*", default=[],
                    help="settings .json files to compare (default: current settings)")
    ap.add_argument("--skip-enhance", action="store_true",
                    help="only score the pages as they are")
    a = ap.parse_args()

    pages = sorted(p for p in Path(a.pages).iterdir() if p.suffix.lower() in IMG_EXT)
    pairs = [(p, Path(a.refs) / (p.stem + ".txt")) for p in pages]
    pairs = [(p, r) for p, r in pairs if r.exists()]
    if not pairs:
        sys.exit("No page has a matching .txt reference in the refs folder.")

    cfgs = [(Path(c).stem, ecfg.load(c)) for c in a.configs] or [("current", proc.CONFIG)]
    totals = {}

    def add(name, value):
        totals.setdefault(name, []).append(value)

    with tempfile.TemporaryDirectory() as tmp:
        for p, r in pairs:
            ref = r.read_text(encoding="utf-8", errors="replace")
            img = read_img(p)
            row = {}
            work = Path(tmp) / "t.png"

            def score(name, im, method=0):
                cv2.imwrite(str(work), with_border(im))
                row[name] = cer(ref, ocr(work, a.lang, method))
                add(name, row[name])

            score("original", img)
            if not a.skip_enhance:
                for name, cfg in cfgs:
                    enh = proc.enhance_color(img, cfg)
                    score(f"enh:{name}", enh)
                    score(f"bw:{name}", proc.enhance_bw(img, cfg))
                score("enh+sauvola", proc.enhance_color(img, cfgs[0][1]), method=2)
            print(f"{p.name:30s} " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()))

    print("\nMean CER (lower is better):")
    base = np.mean(totals["original"])
    for name, vals in sorted(totals.items(), key=lambda kv: np.mean(kv[1])):
        m = np.mean(vals)
        print(f"  {name:28s} {m:.3f}   ({(m - base) / max(base, 1e-9) * 100:+.0f}% vs original)")


if __name__ == "__main__":
    main()
