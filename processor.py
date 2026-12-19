"""Image processing: find the book, straighten, split, clean it.

Corners are stored as numbers between 0 and 1 (not pixels), in this order:
top-left, top-right, bottom-right, bottom-left. This way the same corners work
for the small preview and for the big 4K photo.

Modes:
  Original Color  the page as photographed (optional text darkening:
                  original_ink_enabled + gamma)
  Enhanced Document  optional background flattening (flatten_enabled +
                  flatten_level), then unsharp masking (mentor_enhance.py)
  Clean B&W       flatten shadows, then a local threshold (local darkest/brightest
                  level, or Sauvola), then dust removal (pure OpenCV/NumPy)

All numbers come from enhance_config.EnhanceConfig. The Settings dialog calls
set_config() so changes apply to the next capture without a restart.
"""
import cv2
import numpy as np

import enhance_config as ecfg
import mentor_enhance

MODE_NAMES = ["Original Color", "Enhanced Document", "Clean B&W"]
ORIGINAL, MENTOR, BW = 0, 1, 2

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


# ---------------------------------------------------- shadow flattening -----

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


FLATTEN_MAX_SCALE = 2.5   # background flattening never brightens a spot more than this


def flatten_background(img, level=1.0):
    """Even out uneven light (shadows, dark book gutter, one side brighter).

    Changes only brightness: every pixel is multiplied by a smooth factor, so
    letters keep their shape and position. It never moves or redraws anything.
    level 0.0 = no change, 1.0 = full flattening, in between = a blend of the
    original and the flattened page.
    """
    level = float(max(0.0, min(1.0, level)))
    if level <= 0.0:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    k = max(7, (max(small.shape) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)    # ink is replaced by paper level
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3.0)               # smooth, so no blocky edges
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    scale = np.minimum(255.0 / np.maximum(bg, 1.0), FLATTEN_MAX_SCALE)
    src = img.astype(np.float32)
    flat = src * (scale[..., None] if img.ndim == 3 else scale)
    out = src * (1.0 - level) + flat * level
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------- original-colour darkening ----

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
    if cfg.gamma <= 1.0:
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


def _odd(n):
    return int(n) | 1


BW_WINDOW_IN = 0.14      # window for the local darkest / brightest level, in inches
BW_MIN_CONTRAST = 40     # grey levels: less ink-to-paper contrast than this is blank paper / shadow
BW_SPECK_IN2 = 0.00007   # black dots smaller than this (x dpi squared, at least 2 px) are dust


def remove_specks(out, dpi):
    """Turn tiny isolated black dots (dust, noise) white. A full stop is far bigger than this."""
    min_area = max(2, int(BW_SPECK_IN2 * dpi * dpi))
    n, lab, st, _ = cv2.connectedComponentsWithStats((out == 0).astype(np.uint8), connectivity=8)
    ids = np.nonzero(st[:, 4] < min_area)[0]
    ids = ids[ids != 0]
    if ids.size:
        out[np.isin(lab, ids)] = 255
    return out


def _binarize_local(gray, cfg):
    """"WOLF" mode: threshold between the LOCAL darkest and brightest level.

    Every spot is compared with the ink and paper right around it, not with the darkest
    pixel of the whole page. So soft text next to a big black headline, a stamp or a dark
    border is not lost, and blank paper or a shadow (no ink-to-paper contrast) stays white.
    "Sensitivity (k)": a higher k puts the threshold closer to the ink (thinner letters).
    """
    dpi = max(gray.shape) / cfg.page_long_edge_in
    win = _odd(max(9, BW_WINDOW_IN * dpi))
    h, w = gray.shape
    s = 4 if max(h, w) > 1600 else 1                  # measure on a smaller copy (faster)
    small = cv2.resize(gray, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA) \
        if s > 1 else gray
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(max(3, win // s)),) * 2)
    lo = cv2.erode(small, kern).astype(np.float32)    # local darkest level (ink)
    hi = cv2.dilate(small, kern).astype(np.float32)   # local brightest level (paper)
    sig = max(1.0, win / s / 3.0)
    lo = cv2.GaussianBlur(lo, (0, 0), sig)
    hi = cv2.GaussianBlur(hi, (0, 0), sig)
    if s > 1:
        lo = cv2.resize(lo, (w, h), interpolation=cv2.INTER_LINEAR)
        hi = cv2.resize(hi, (w, h), interpolation=cv2.INTER_LINEAR)
    frac = float(np.clip(0.85 - cfg.bw_k, 0.25, 0.45))  # k = 0.5 -> 35%; capped at 45% so a low k cannot make blobs
    ink = (gray.astype(np.float32) < lo + frac * (hi - lo)) & ((hi - lo) > BW_MIN_CONTRAST)
    return np.where(ink, 0, 255).astype(np.uint8)


def _binarize_sauvola(gray, cfg):
    """Sauvola local threshold (unchanged). Window = bw_window_scale x DPI."""
    dpi = max(gray.shape) / cfg.page_long_edge_in
    win = max(15, int(cfg.bw_window_scale * dpi)) | 1
    g = gray.astype(np.float64)
    m = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    m2 = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    s = np.sqrt(np.maximum(m2 - m * m, 0.0))
    t = m * (1.0 + cfg.bw_k * (s / 128.0 - 1.0))
    return np.where(g > t, 255, 0).astype(np.uint8)


def binarize(gray, cfg=None):
    """Grey page -> pure black / white (0 / 255), then dust removal.

    "WOLF" (default) uses the local-darkest/brightest method above; "SAUVOLA" is the
    classic Sauvola window threshold.
    """
    cfg = _cfg(cfg)
    out = _binarize_sauvola(gray, cfg) if cfg.bw_algorithm == "SAUVOLA" else _binarize_local(gray, cfg)
    return remove_specks(out, max(gray.shape) / cfg.page_long_edge_in)


def enhance_bw(img, cfg=None):
    cfg = _cfg(cfg)
    img = _prepare(img, cfg)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return binarize(flatten_luma(gray, cfg), cfg)


def enhance(img, mode, cfg=None):
    cfg = _cfg(cfg)
    if mode == ORIGINAL and cfg.original_ink_enabled:
        return darken_original_ink(img, cfg)
    if mode == BW:
        return enhance_bw(img, cfg)
    if mode == MENTOR:
        # Optional step 0: even out the page light (brightness only).
        # Then the mentor's darkening and unsharp masking, unchanged.
        if getattr(cfg, "flatten_enabled", False):
            img = flatten_background(img, getattr(cfg, "flatten_level", 1.0))
        return mentor_enhance.mentor_clean(img, cfg)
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