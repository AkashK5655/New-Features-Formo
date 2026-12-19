"""Background flattening test (does NOT touch Formo or your original pages).

Usage (VS Code terminal, in D:\\New-Features-Formo):
    python flatten_test.py <picture or folder>
Example:
    python flatten_test.py scans\\session_001\\Page_001.jpg

Writes <name>_flat.jpg into a new folder "flatten_out" and prints the numbers.
Method: estimate the blank-paper brightness (same idea as mentor_enhance._paper_level),
then divide the page by it. Only brightness changes; letters are never redrawn.
Pure OpenCV and NumPy.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path("flatten_out")


def paper_level(gray):
    """Blank-paper brightness at every pixel (morphological close on a small copy)."""
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    k = max(7, (max(small.shape) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3.0)          # smooth, so no blocky edges
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def flatten(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = np.maximum(paper_level(gray).astype(np.float32), 1.0)
    scale = 255.0 / bg                                   # shaded paper is scaled up to white
    out = bgr.astype(np.float32) * scale[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def stats(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    left, right = g[:, : w // 10], g[:, -w // 10:]       # page edges: shadow shows here
    return (f"paper(p95)={np.percentile(g, 95):.0f}  ink(p2)={np.percentile(g, 2):.0f}  "
            f"mean={g.mean():.1f}  left-edge mean={left.mean():.0f}  right-edge mean={right.mean():.0f}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    src = Path(sys.argv[1])
    files = ([src] if src.is_file() else
             sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")))
    if not files:
        print("No pictures found.")
        return
    OUT.mkdir(exist_ok=True)
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"{f.name}: cannot read")
            continue
        res = flatten(img)
        dest = OUT / (f.stem + "_flat.jpg")
        cv2.imwrite(str(dest), res, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"{f.name}\n  before: {stats(img)}\n  after : {stats(res)}\n  saved : {dest}")
    print("Done. Your original pictures were not changed.")


if __name__ == "__main__":
    main()
