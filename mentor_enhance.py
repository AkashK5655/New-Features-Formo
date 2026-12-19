"""Enhanced Document mode (classic image processing only, no AI, nothing is redrawn).

Steps, in this order. Only the last one is the mentor's algorithm:

  1. Flatten background   (optional: "Flatten background" in Clean-up settings)
        Evens out shadows, a dark book gutter and one side being brighter.
        It only changes BRIGHTNESS, by the same factor for all pixels that share
        the same paper area, so letter shapes cannot change.
  2. Darken text          (optional: "Text darkness (Enhanced Doc)", 1.0 = off)
        One tone curve applied to the whole page, relative to the local paper.
  3. Unsharp masking      (the mentor's step, always on)
        Gaussian blur + cv2.addWeighted: "mild" = amount 0.5, sigma 1.2.
        Done on the brightness channel only, so colours get no coloured fringes.

With the defaults (flatten off, darkness 1.0) the result is the mentor's pure
unsharp masking, as before.

Settings read from cfg (enhance_config.EnhanceConfig):
    mentor_gamma, flatten_enabled, flatten_level, max_gain
Pure OpenCV and NumPy.
"""
import cv2
import numpy as np

SHARPEN_AMOUNT = 0.5      # his "mild". 1.0 = his "strong", 0 = off
SHARPEN_SIGMA = 1.2
SHARPEN_NOISE_FLOOR = 0   # grey levels. 0 = his pure algorithm. 2 to 3 leaves blank-paper
                          # noise alone (edges are boosted the same either way)


def _paper_level(l):
    """Blank-paper brightness of a uint8 brightness channel, smooth and shadow-aware.

    A morphological CLOSE on a small copy replaces dark ink (and thin ruled lines)
    with the paper around them. The window is about 6% of the long edge: wider than
    any stroke, so writing does not leak into the paper estimate.
    """
    h, w = l.shape[:2]
    scale = max(1, int(round(max(h, w) / 900.0)))
    small = cv2.resize(l, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    k = max(7, int(max(small.shape) * 0.06)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.medianBlur(bg, min(k, 255) | 1)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 4.0)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def _flatten(bgr, level, max_gain):
    """Brighten darker paper areas towards the typical paper brightness (brightness only)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l = lab[..., 0]
    bg = np.maximum(_paper_level(l).astype(np.float32), 1.0)
    target = float(np.percentile(bg, 90))                 # the page's normal paper brightness
    gain = np.clip(target / bg, 1.0, max(1.0, float(max_gain))) ** float(level)
    lab[..., 0] = np.clip(l.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _darken(bgr, gamma):
    """Darken ink relative to the local paper (paper stays the same). Hue is kept."""
    l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
    bg = np.maximum(_paper_level(l).astype(np.float32), 1.0)
    rel = np.clip(l.astype(np.float32) / bg, 0.0, 1.0)
    factor = rel ** (gamma - 1.0)
    return np.clip(bgr.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)


def _unsharp(bgr, amount, sigma, floor):
    """Unsharp masking on the brightness channel: L + amount * (L - blur(L))."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l = lab[..., 0].astype(np.float32)
    detail = l - cv2.GaussianBlur(l, (0, 0), sigma)
    if floor > 0:                                          # ignore tiny differences (noise)
        detail = np.sign(detail) * np.maximum(np.abs(detail) - floor, 0.0)
    lab[..., 0] = np.clip(np.rint(l + amount * detail), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def mentor_clean(bgr, cfg=None):
    """Return the page cleaned: (flatten) -> (darken) -> unsharp masking."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    out = bgr
    if cfg is not None and bool(getattr(cfg, "flatten_enabled", False)):
        level = float(getattr(cfg, "flatten_level", 1.0))
        if level > 0.0:
            out = _flatten(out, level, getattr(cfg, "max_gain", 1.5))
    gamma = float(getattr(cfg, "mentor_gamma", 1.0)) if cfg is not None else 1.0
    if gamma > 1.0:
        out = _darken(out, gamma)
    if SHARPEN_AMOUNT > 0:
        out = _unsharp(out, SHARPEN_AMOUNT, SHARPEN_SIGMA, SHARPEN_NOISE_FLOOR)
    return out