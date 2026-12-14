"""Image processing: find the book, straighten, split, clean it.

Corners are stored as numbers between 0 and 1 (not pixels), in this order:
top-left, top-right, bottom-right, bottom-left. This way the same corners work
for the small preview and for the big 4K photo.

Enhancement (OCR-safe). Every step is a smooth division, a tone curve that
treats each pixel alone, or a bounded unsharp mask, so letter shapes are not
moved or reshaped:
  1. denoise / optional enlarge     (settings: denoise, upscale_max)
  2. white balance                  (settings: white_background)
  3. shadow flattening on L only    (settings: paper_kernel_frac, max_gain)
  4. ink darkening: levels + gamma  (settings: gamma, black/white point)
  5. sharpen brightness only        (settings: sharpen, sigma, threshold)
  5b. keep original colours         (settings: keep_paper_tone: shadows and
                                     ink only, colours never change)
  5c. original-mode text darkening  (opt-in: original_ink_enabled)
  6. colour boost, neutral paper    (settings: chroma_boost, white_background)
  B&W mode: flatten, then local Wolf/Sauvola threshold (pure OpenCV/NumPy).

All numbers come from enhance_config.EnhanceConfig. The Settings dialog calls
set_config() so changes apply to the next capture without a restart.
"""
import cv2
import numpy as np

import enhance_config as ecfg

MODE_NAMES = ["Original Color", "Enhanced Document", "Clean B&W"]
ORIGINAL, ENHANCED, BW = 0, 1, 2

CONFIG = ecfg.load()


def set_config(cfg):
    """Use new settings from now on (called by the Settings dialog)."""
    global CONFIG
    CONFIG = cfg


def _cfg(cfg):
    return cfg if cfg is not None else CONFIG


# ------------------------------------------------------ page detection ------

def order_points(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)],
                     pts[np.argmin(d)],
                     pts[np.argmax(s)],
                     pts[np.argmax(d)]],
                    dtype=np.float32)


def detect_page(frame, min_area_frac=0.15, work_size=640):
    h, w = frame.shape[:2]
    s = work_size / max(h, w)
    small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < min_area_frac * sh * sw:
        return None

    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))

    quad = order_points(quad) / np.array([sw, sh], dtype=np.float32)
    return np.clip(quad, 0, 1)


def warp_page(frame, norm_corners):
    h, w = frame.shape[:2]
    src = order_points(np.asarray(norm_corners) * np.array([w, h], dtype=np.float32))
    tl, tr, br, bl = src
    out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, M, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def split_spread(img, offset_frac=0.0):
    w = img.shape[1]
    x = int(round(w / 2 + offset_frac * w))
    x = max(1, min(w - 1, x))
    return img[:, :x], img[:, x:]


# ---------------------------------------------------------------- quality ----

def sharpness(img):
    """Higher = sharper. Measured on the middle of the picture at full size."""
    h, w = img.shape[:2]
    crop = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def pick_sharpest(frames):
    """Return the sharpest frame from a list (avoids motion-blurred / out-of-focus ones)."""
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    return max(frames, key=sharpness)


def _prepare(img, cfg):
    """Light denoise, then (only if enabled) enlarge small pages."""
    long_side = max(img.shape[:2])
    if cfg.denoise:
        if long_side <= 1500:      # phone-sized pages: stronger denoise (about 0.3 s)
            img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 5, 15)
        elif long_side <= 2400:    # medium pages: cheaper filter
            img = cv2.bilateralFilter(img, 5, 30, 5)
    if cfg.upscale_max > 1.0 and long_side < cfg.min_long_side:
        s = min(cfg.min_long_side / long_side, cfg.upscale_max)
        if s > 1.05:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
    return img


def _white_balance(img):
    sample = img[::8, ::8].reshape(-1, 3).astype(np.float32)
    white = np.percentile(sample, 97, axis=0)
    gain = np.clip(238.0 / np.maximum(white, 1.0), 0.8, 2.2)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


# -------------------------------------------------- 1. shadow flattening -----

def estimate_paper(ch, frac, work_long_edge=900):
    """Blank-paper brightness of one uint8 channel.

    A morphological CLOSE replaces dark ink with the surrounding paper, then a
    median blur removes blocky artefacts. Done on a ~900 px copy for speed.
    frac = window as a share of the long edge: it must be wider than the
    thickest stroke, or thick strokes leak into the paper estimate.
    """
    h, w = ch.shape
    scale = max(1, round(max(h, w) / work_long_edge))
    small = cv2.resize(ch, (max(1, w // scale), max(1, h // scale)),
                       interpolation=cv2.INTER_AREA)
    k = max(7, int(max(small.shape) * frac)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.medianBlur(bg, min(k, 255))
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def flatten_luma(ch, cfg):
    """Divide a brightness channel by its paper estimate (shadows disappear).

    max_gain stops very dark areas (page edge, deep gutter) being blown up.
    Works on L of LAB or on a grey image.
    """
    bg = estimate_paper(ch, cfg.paper_kernel_frac).astype(np.float32)
    bg = np.maximum(bg, 255.0 / cfg.max_gain)
    return np.clip(np.rint(ch.astype(np.float32) * (255.0 / bg)), 0, 255).astype(np.uint8)


# ------------------------------------------------ 2. ink darkening (levels) --

def levels_curve(l, cfg):
    """Black point, white point, gamma, applied to every pixel alone.

    One increasing curve, so stroke shapes cannot change (unlike erosion).
    """
    sample = l[::2, ::2]
    black = min(float(np.percentile(sample, cfg.black_pct)), float(cfg.max_black))
    white = min(float(np.percentile(sample, cfg.white_pct)), float(cfg.paper_white_cap))
    if white - black < 60:               # blank / flat page: leave alone
        return l
    x = np.arange(256, dtype=np.float32)
    t = np.clip((x - black) / (white - black), 0.0, 1.0)
    lut = np.round(255.0 * t ** cfg.gamma).astype(np.uint8)
    return cv2.LUT(l, lut)


# ----------------------------------------------------------- 3. sharpen -----

def sharpen_luma(l, cfg):
    """Unsharp mask on brightness only, ignoring tiny differences."""
    amount = ecfg.sharpen_amount(cfg)
    if amount <= 0:
        return l
    sigma = cfg.sharpen_sigma if cfg.sharpen_sigma > 0 else max(0.6, max(l.shape) / 3000.0)
    lf = l.astype(np.float32)
    detail = lf - cv2.GaussianBlur(lf, (0, 0), sigma)
    out = np.where(np.abs(detail) >= cfg.sharpen_threshold, lf + amount * detail, lf)
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------ 4. colour -----

def _boost_chroma(a, b, factor):
    """Stronger colours. Neutral (grey / white paper) stays neutral."""
    if factor == 1.0:
        return a, b
    a = np.clip((a.astype(np.float32) - 128.0) * factor + 128.0, 0, 255).astype(np.uint8)
    b = np.clip((b.astype(np.float32) - 128.0) * factor + 128.0, 0, 255).astype(np.uint8)
    return a, b


def _neutralize_paper(l, a, b):
    """Remove the tint from PAPER only (bright and nearly colourless pixels)."""
    chroma = np.hypot(a.astype(np.float32) - 128.0, b.astype(np.float32) - 128.0)
    w = np.clip((l.astype(np.float32) - 175.0) / 30.0, 0.0, 1.0) \
        * np.clip(1.0 - chroma / 22.0, 0.0, 1.0)
    wn = w * 0.9
    a2 = ((a.astype(np.float32) - 128.0) * (1.0 - wn) + 128.0).astype(np.uint8)
    b2 = ((b.astype(np.float32) - 128.0) * (1.0 - wn) + 128.0).astype(np.uint8)
    return a2, b2


# ------------------------------------------------------------ deep (opt-in) --

_DEEP_ENGINE = None


def deep_available():
    try:
        import rapid_undistorted  # noqa: F401
        return True
    except Exception:
        return False


def deep_clean(img):
    """Optional GCDRNet-based unshadow via rapid-undistorted. Not tested here.

    The library reads from disk, so the page goes through a temporary PNG.
    Install it in a separate virtual environment first and check that it does
    not replace your OpenCV build.
    """
    global _DEEP_ENGINE
    import os
    import tempfile
    from rapid_undistorted.inference import InferenceEngine
    if _DEEP_ENGINE is None:
        _DEEP_ENGINE = InferenceEngine()
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        cv2.imwrite(path, img)
        out, _ = _DEEP_ENGINE(path, ["unshadow"])
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return out


# ------------------------------------------------------------ enhancers -----

def paper_mask(img):
    """Soft 0..1 mask: 1 on the paper, 0 on a coloured desk / cardboard.

    Paper has almost no colour, a desk usually has more. Works on a small copy.
    If the picture is all paper (no desk found), the mask is all 1.
    """
    h, w = img.shape[:2]
    s = 400.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = cv2.GaussianBlur(lab[..., 1], (0, 0), 4)
    b = cv2.GaussianBlur(lab[..., 2], (0, 0), 4)
    # colour strength relative to brightness: dark cardboard has small chroma
    # in absolute terms, but is still clearly coloured compared with paper
    chroma = np.hypot(a - 128.0, b - 128.0) / (0.3 + lab[..., 0] / 255.0)
    c8 = np.clip(chroma * 6.0, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(c8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu /= 6.0
    lo, hi = chroma[chroma < otsu], chroma[chroma >= otsu]
    if lo.size == 0 or hi.size == 0 or np.median(hi) - np.median(lo) < 8.0:
        return np.ones((h, w), np.float32)            # no desk: all paper
    # strict: close to the paper's own colour, so desk next to the page is excluded
    thr = float(np.median(lo)) + 0.35 * (float(np.median(hi)) - float(np.median(lo)))
    m = (chroma < thr).astype(np.uint8) * 255
    k = max(5, int(max(m.shape) * 0.03)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = np.zeros_like(m)
    for c in cnts:
        if cv2.contourArea(c) > 0.02 * m.size:
            cv2.drawContours(keep, [c], -1, 255, -1)  # filled: stamps / text inside stay paper
    if keep.mean() < 0.15 * 255:
        return np.ones((h, w), np.float32)
    e = max(3, int(max(keep.shape) * 0.012)) | 1
    keep = cv2.erode(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
    keep = cv2.GaussianBlur(keep.astype(np.float32) / 255.0, (0, 0), 2.0)
    return cv2.resize(keep, (w, h), interpolation=cv2.INTER_LINEAR)


def darken_original_ink(img, cfg):
    """Darken page content relative to local paper while preserving its colours."""
    if not cfg.ink_enabled or cfg.gamma <= 1.0:
        return img

    mask = paper_mask(img)
    l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    l_for_bg = np.where(mask > 0.5, l, np.uint8(255)).astype(np.uint8) \
        if mask.min() < 0.5 else l
    bg = np.maximum(estimate_paper(l_for_bg, cfg.paper_kernel_frac).astype(np.float32), 1.0)
    relative_luma = np.clip(l.astype(np.float32) / bg, 0.0, 1.0)
    darkening = relative_luma ** (cfg.gamma - 1.0)
    factor = 1.0 - mask * (1.0 - darkening)
    return np.clip(img.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)


def enhance_keep_colour(img, cfg):
    """Remove shadows and darken ink on the PAGE only; colours never change.

    Each pixel is only multiplied by one number (same for B, G and R), so the
    hue of paper and stamps stays. A paper mask keeps the desk / cardboard
    around the page exactly as it was:
      - shadow gain  = brightest paper level / local paper level
      - ink darkening = (brightness / paper level) ** (gamma - 1), only below paper
    No white balance, no colour boost, no white paper.
    """
    mask = paper_mask(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = lab[..., 0]
    # paper level is measured on paper pixels only, so the desk cannot affect it
    l_for_bg = np.where(mask > 0.5, l, np.uint8(255)).astype(np.uint8) if mask.min() < 0.5 else l
    bg = estimate_paper(l_for_bg, cfg.paper_kernel_frac).astype(np.float32)
    on_paper = bg[mask > 0.5] if mask.min() < 0.5 else bg
    ref = max(float(np.percentile(on_paper, 95)), 1.0)
    gain = np.clip(ref / np.maximum(bg, ref / cfg.max_gain), 1.0, cfg.max_gain)
    out = img.astype(np.float32) * gain[..., None]
    if cfg.ink_enabled and cfg.gamma > 1.0:
        lum = np.clip(l.astype(np.float32) * gain / ref, 0.0, 1.0)
        out *= (lum ** (cfg.gamma - 1.0))[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if ecfg.sharpen_amount(cfg) > 0:
        lab2 = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab2[..., 0] = sharpen_luma(lab2[..., 0], cfg)
        out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    if mask.min() < 1.0:                              # desk stays as photographed
        m3 = mask[..., None]
        out = np.clip(out.astype(np.float32) * m3 + img.astype(np.float32) * (1.0 - m3),
                      0, 255).astype(np.uint8)
    return out


def enhance_color(img, cfg=None):
    cfg = _cfg(cfg)
    if cfg.deep_enabled and deep_available():
        try:
            return deep_clean(img)
        except Exception:
            pass                                  # fall back to the normal path
    img = _prepare(img, cfg)
    if cfg.keep_paper_tone:
        return enhance_keep_colour(img, cfg)
    if cfg.white_background:
        img = _white_balance(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = flatten_luma(l, cfg)
    if cfg.ink_enabled:
        l = levels_curve(l, cfg)
    l = sharpen_luma(l, cfg)
    a, b = _boost_chroma(a, b, cfg.chroma_boost)
    if cfg.white_background:
        a, b = _neutralize_paper(l, a, b)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def binarize(gray, cfg=None):
    """Local threshold (Wolf or Sauvola) on a flattened grey image. 0 / 255.

    Window = bw_window_scale x DPI. A window smaller than a stroke makes thick
    letters hollow, so it grows with the image instead of being fixed.
    """
    cfg = _cfg(cfg)
    dpi = max(gray.shape) / cfg.page_long_edge_in
    win = max(15, int(cfg.bw_window_scale * dpi)) | 1
    g = gray.astype(np.float64)
    m = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    m2 = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    s = np.sqrt(np.maximum(m2 - m * m, 0.0))
    k = cfg.bw_k
    if cfg.bw_algorithm == "SAUVOLA":
        t = m * (1.0 + k * (s / 128.0 - 1.0))
    else:  # WOLF
        lo = float(g.min())
        r = max(float(s.max()), 1e-6)
        t = (1.0 - k) * m + k * lo + k * (s / r) * (m - lo)
    return np.where(g > t, 255, 0).astype(np.uint8)


def enhance_bw(img, cfg=None):
    cfg = _cfg(cfg)
    img = _prepare(img, cfg)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return binarize(flatten_luma(gray, cfg), cfg)


def enhance(img, mode, cfg=None):
    cfg = _cfg(cfg)
    if mode == ORIGINAL and cfg.original_ink_enabled:
        return darken_original_ink(img, cfg)
    if mode == ENHANCED:
        return enhance_color(img, cfg)
    if mode == BW:
        return enhance_bw(img, cfg)
    return img


# ------------------------------------------------------- crop + straighten ----
TRIM_INSET = 0.008       # always cut this share (0.8%) off every outer edge of the page
TRIM_MAX = 0.04          # edge-clean-up never removes more than 4% per side
AUTO_DESKEW = True       # level slightly sloping text lines
DESKEW_MAX_DEG = 3.0     # only correct slopes up to this many degrees
DESKEW_MIN_DEG = 0.15    # ignore tiny slopes


def trim_borders(img):
    """Cut dark table / shadow borders and a thin safety margin off the outer edges."""
    h, w = img.shape[:2]
    s = 400.0 / max(h, w)
    g = cv2.cvtColor(cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                                interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) \
        if img.ndim == 3 else cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                                         interpolation=cv2.INTER_AREA)
    gh, gw = g.shape
    rows = g.mean(axis=1)
    cols = g.mean(axis=0)
    paper_r = np.median(rows[gh // 4: 3 * gh // 4])
    paper_c = np.median(cols[gw // 4: 3 * gw // 4])

    def cut(profile, paper, n):
        limit = int(n * TRIM_MAX)
        a = 0
        while a < limit and profile[a] < 0.65 * paper:
            a += 1
        b = 0
        while b < limit and profile[n - 1 - b] < 0.65 * paper:
            b += 1
        return a, b

    top, bot = cut(rows, paper_r, gh)
    left, right = cut(cols, paper_c, gw)
    top = top / gh + TRIM_INSET
    bot = bot / gh + TRIM_INSET
    left = left / gw + TRIM_INSET
    right = right / gw + TRIM_INSET
    y0, y1 = int(round(top * h)), int(round(h - bot * h))
    x0, x1 = int(round(left * w)), int(round(w - right * w))
    if y1 - y0 < h * 0.5 or x1 - x0 < w * 0.5:
        return img
    return img[y0:y1, x0:x1]


def estimate_skew(img):
    """Angle (degrees) that levels the text lines, or 0.0 if unsure."""
    h, w = img.shape[:2]
    s = 700.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (3, 3), 0), 255,
                                cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    if np.count_nonzero(ink) < 0.004 * ink.size:
        return 0.0
    sh, sw = ink.shape
    c = (sw / 2.0, sh / 2.0)

    def score(angle):
        M = cv2.getRotationMatrix2D(c, angle, 1.0)
        r = cv2.warpAffine(ink, M, (sw, sh), flags=cv2.INTER_NEAREST).astype(np.float32)
        p = r[int(sh * 0.05): int(sh * 0.95), int(sw * 0.05): int(sw * 0.95)].sum(axis=1)
        return float(np.sum(np.diff(p) ** 2))

    base = score(0.0)
    best_a, best_s = 0.0, base
    for a in np.arange(-DESKEW_MAX_DEG, DESKEW_MAX_DEG + 0.01, 0.25):
        sc = score(a)
        if sc > best_s:
            best_a, best_s = float(a), sc
    for a in np.arange(best_a - 0.2, best_a + 0.21, 0.05):
        sc = score(a)
        if sc > best_s:
            best_a, best_s = float(a), sc
    if best_s < base * 1.05 or abs(best_a) < DESKEW_MIN_DEG:
        return 0.0
    return best_a


def deskew(img):
    if not AUTO_DESKEW:
        return img
    angle = estimate_skew(img)
    if angle == 0.0:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def process_capture(frame, norm_corners, split, mode, offset_frac=0.0, cfg=None):
    """Warp, trim, split, deskew, enhance. `cfg` is optional (default: CONFIG)."""
    if norm_corners is not None:
        flat = trim_borders(warp_page(frame, norm_corners))
    else:
        flat = frame
    pages = list(split_spread(flat, offset_frac)) if split else [flat]
    if norm_corners is not None:
        pages = [deskew(p) for p in pages]
    return [enhance(p, mode, cfg) for p in pages]