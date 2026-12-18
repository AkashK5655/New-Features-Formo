"""Enhanced Document mode: unsharp masking (his algorithm) + optional darkness.

Sharpening: Gaussian blur + cv2.addWeighted, from the mentor's text_enhance.py
("mild" = amount 0.5, sigma 1.2).
Darkness: OFF by default (mentor_gamma = 1.0). Set "Text darkness (Enhanced Doc)" under
"Enhanced Document" in Clean-up settings to darken text. It is NOT part of the
mentor's algorithm. It darkens only pixels that are darker than the local paper.
Pure OpenCV and NumPy.
"""
import cv2
import numpy as np

SHARPEN_AMOUNT = 0.5   # his "mild". 1.0 = his "strong", 0 = off
SHARPEN_SIGMA = 1.2


def _paper_level(l):
    """Blank-paper brightness (morphological close on a small copy)."""
    h, w = l.shape[:2]
    small = cv2.resize(l, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    k = max(7, (max(small.shape) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def _darken(bgr, gamma):
    """Darken ink relative to the local paper. Colours keep their hue."""
    l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
    bg = np.maximum(_paper_level(l).astype(np.float32), 1.0)
    rel = np.clip(l.astype(np.float32) / bg, 0.0, 1.0)
    factor = rel ** (gamma - 1.0)
    return np.clip(bgr.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)


def mentor_clean(bgr, cfg=None):
    """Return the page sharpened (and optionally darkened)."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    out = bgr
    gamma = float(getattr(cfg, "mentor_gamma", 1.0)) if cfg is not None else 1.0
    if gamma > 1.0:
        out = _darken(out, gamma)
    if SHARPEN_AMOUNT > 0:
        blur = cv2.GaussianBlur(out, (0, 0), SHARPEN_SIGMA)
        out = cv2.addWeighted(out, 1.0 + SHARPEN_AMOUNT, blur, -SHARPEN_AMOUNT, 0)
    return out