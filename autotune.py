"""Auto-tune enhancement settings by reading accuracy (OCR).

Put page photos and their correct typed text in ONE folder, same name:
    pages/p1.jpg  + pages/p1.txt
    pages/p2.jpg  + pages/p2.txt
Then run (from the FORMO folder, venv active):
    python autotune.py pages --lang eng
    python autotune.py pages --lang hin+eng --mode bw
    python autotune.py pages --apply        # also save the best as your settings

It first scores the original photo and the three presets, then improves the best
one step by step (darkness, sharpness, paper white, and B&W values) keeping
only changes that lower the error. Needs Tesseract and pytesseract.
Result: enhance_autotune.json (load by copying to
~/.formo_scanner/enhance_config.json, or use --apply).
"""
import argparse
import copy
import re
import sys
from pathlib import Path

import cv2
import numpy as np

import enhance_config as ecfg
import processor as proc

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _norm(t):
    return re.sub(r"\s+", " ", t).strip()


def edit_distance(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    ref, hyp = _norm(ref), _norm(hyp)
    return edit_distance(ref, hyp) / max(len(ref), 1)


def ocr(img, lang):
    import pytesseract
    return pytesseract.image_to_string(img, lang=lang, config="--psm 6")


def load_pages(folder, crop=True):
    pages = []
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        txt = p.with_suffix(".txt")
        if not txt.exists():
            print(f"skip {p.name}: no {txt.name}")
            continue
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"skip {p.name}: cannot read")
            continue
        if crop:
            q = proc.detect_page(img)
            if q is not None:
                img = proc.trim_borders(proc.warp_page(img, q))
        pages.append((p.name, img, txt.read_text(encoding="utf-8")))
    return pages


def score(pages, cfg, mode, lang):
    errs = [cer(ref, ocr(proc.enhance(img, mode, cfg), lang)) for _, img, ref in pages]
    return float(np.mean(errs))


def tune(pages, mode, lang, log=print):
    results = []

    def run(label, cfg):
        s = score(pages, ecfg.clamp(copy.deepcopy(cfg)), mode, lang)
        results.append((s, label))
        log(f"  {s * 100:6.2f}% error   {label}")
        return s

    base_err = float(np.mean([cer(r, ocr(i, lang)) for _, i, r in pages]))
    log(f"  {base_err * 100:6.2f}% error   original photo (no enhancement)")

    best_cfg, best = None, 9.9
    for name in ecfg.PRESETS:
        cfg = ecfg.preset(name)
        s = run(f"preset: {name}", cfg)
        if s < best:
            best, best_cfg = s, cfg
    log("Improving the best preset...")

    if mode == proc.BW:
        steps = [("bw_k", [0.1, 0.2, 0.3, 0.4]),
                 ("bw_window_scale", [0.2, 0.33, 0.5]),
                 ("bw_algorithm", ["WOLF", "SAUVOLA"])]
    else:
        steps = [("gamma", [1.0, 1.15, 1.3, 1.5, 1.7]),
                 ("sharpen", ["off", "mild", "strong"]),
                 ("paper_white_cap", [232, 240, 248]),
                 ("max_gain", [2.0, 4.0])]
    for key, values in steps:
        for v in values:
            if getattr(best_cfg, key) == v:
                continue
            trial = copy.deepcopy(best_cfg)
            setattr(trial, key, v)
            s = run(f"{key} = {v}", trial)
            if s < best - 1e-9:
                best, best_cfg = s, ecfg.clamp(trial)
    return base_err, best, best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--mode", choices=["enhanced", "bw"], default="enhanced")
    ap.add_argument("--no-crop", action="store_true",
                    help="pages are already flat single pages")
    ap.add_argument("--out", default="enhance_autotune.json")
    ap.add_argument("--apply", action="store_true",
                    help="also save the best as your normal settings")
    a = ap.parse_args()

    pages = load_pages(a.folder, crop=not a.no_crop)
    if not pages:
        sys.exit("No image + .txt pairs found in that folder.")
    print(f"{len(pages)} page(s), language {a.lang}, mode {a.mode}")
    mode = proc.BW if a.mode == "bw" else proc.ENHANCED
    base, best, cfg = tune(pages, mode, a.lang)
    ecfg.save(cfg, a.out)
    print(f"\nBest: {best * 100:.2f}% error (original photo {base * 100:.2f}%).")
    print(f"Saved: {a.out}")
    if best >= base:
        print("Enhancement did not beat the original for this reading test. "
              "Check the pages visually before using these values.")
    if a.apply:
        print(f"Applied to: {ecfg.save(cfg)}  (restart the app)")


if __name__ == "__main__":
    main()
