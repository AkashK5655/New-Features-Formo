"""Image processing: find the book, straighten, split, clean it.

Corners are stored as numbers between 0 and 1 (not pixels), in this order:
top-left, top-right, bottom-right, bottom-left. This way the same corners work
for the small preview and for the big 4K photo.

Quality steps (enhanced / B&W modes):
  1. light denoise      - smooths phone-camera grain and video compression blocks
  2. upscale            - small pages are enlarged (up to 2.5x) so text is smoother
  3. shadow flattening  - evens out the paper brightness
  4. sharpen            - unsharp mask on brightness only (colours stay clean)
  5. colour boost       - keeps pen colours vivid in Enhanced mode
"""
import cv2
import numpy as np

MODE_NAMES = ["Original Color", "Enhanced Document", "Clean B&W"]
ORIGINAL, ENHANCED, BW = 0, 1, 2

MIN_LONG_SIDE = 2200     # pages smaller than this are upscaled toward it
MAX_UPSCALE = 2.5        # never enlarge more than this (more adds no detail)
SHARPEN_AMOUNT = 0.9     # 0 = off, 0.7 = normal, 1.5 = strong
SHARPEN_SIGMA = 1.7      # size of detail that gets sharpened (bigger = rescues softer text)
CHROMA_BOOST = 1.3       # Enhanced mode colour strength: 1.0 = off, 1.5 = vivid, 2.0 = strong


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


def _prepare(img):
    """Light denoise, then enlarge small pages so text is smoother."""
    long_side = max(img.shape[:2])
    if long_side <= 1500:      # phone-sized pages: stronger denoise (about 0.3 s)
        img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 5, 15)
    elif long_side <= 2400:    # medium pages: cheaper filter
        img = cv2.bilateralFilter(img, 5, 30, 5)
    if long_side < MIN_LONG_SIDE:
        s = min(MIN_LONG_SIDE / long_side, MAX_UPSCALE)
        if s > 1.05:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
    return img


def _white_balance(img):
    sample = img[::8, ::8].reshape(-1, 3).astype(np.float32)
    white = np.percentile(sample, 97, axis=0)
    gain = np.clip(238.0 / np.maximum(white, 1.0), 0.8, 2.2)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def _paper_gain(l):
    """Brightness correction map that makes uneven paper (shadows, gradients) even."""
    h, w = l.shape
    small = cv2.resize(l, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
    k = max(7, (min(small.shape) // 5) | 1)   # window ~1/5 of the page: big photos are not "lit up"
    bg = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))  # paper, not ink
    bg = cv2.GaussianBlur(bg, (0, 0), 5)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(238.0 / np.maximum(bg, 1.0), 0.75, 1.8)


def _unsharp(l, amount=SHARPEN_AMOUNT, sigma=SHARPEN_SIGMA):
    """Sharpen only real edges (text); flat paper and faint grain are left alone."""
    if amount <= 0:
        return l
    blur = cv2.GaussianBlur(l, (0, 0), sigma)
    sharp = cv2.addWeighted(l, 1.0 + amount, blur, -amount, 0)
    edge = np.abs(l.astype(np.int16) - blur.astype(np.int16)) > 6
    return np.where(edge, sharp, l).astype(np.uint8)


def _boost_chroma(a, b, factor=CHROMA_BOOST):
    """Make colours stronger. Neutral (grey / white paper) stays neutral, ink gets more colour."""
    if factor == 1.0:
        return a, b
    a = np.clip((a.astype(np.float32) - 128.0) * factor + 128.0, 0, 255).astype(np.uint8)
    b = np.clip((b.astype(np.float32) - 128.0) * factor + 128.0, 0, 255).astype(np.uint8)
    return a, b


WHITE_POINT = 222        # after shadow flattening, paper brighter than this becomes pure white
                         # (also hides faint print showing through thin paper). Lower = whiter.
BLACK_POINT = 40         # ink darker than this stays fully dark
PAPER_NEUTRAL = 0.9      # 0 = keep paper tint, 1 = paper colour fully neutral white


def _whiten(l, a, b):
    """Push PAPER to clean white and remove its tint. Photos and ink keep their own look."""
    chroma = np.hypot(a.astype(np.float32) - 128.0, b.astype(np.float32) - 128.0)
    lf = l.astype(np.float32)
    # how "paper-like" a pixel is: bright AND nearly colourless
    w = np.clip((lf - 175.0) / 30.0, 0.0, 1.0) * np.clip(1.0 - chroma / 22.0, 0.0, 1.0)
    x = np.clip((lf - BLACK_POINT) / float(WHITE_POINT - BLACK_POINT), 0.0, 1.0)
    x = (x * x * (3.0 - 2.0 * x) * 0.35 + x * 0.65) * 255.0
    l2 = np.clip(lf * (1.0 - w) + x * w, 0, 255).astype(np.uint8)
    wn = w * PAPER_NEUTRAL
    a2 = ((a.astype(np.float32) - 128.0) * (1.0 - wn) + 128.0).astype(np.uint8)
    b2 = ((b.astype(np.float32) - 128.0) * (1.0 - wn) + 128.0).astype(np.uint8)
    return l2, a2, b2


def enhance_color(img):
    img = _white_balance(_prepare(img))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = np.clip(l.astype(np.float32) * _paper_gain(l), 0, 255).astype(np.uint8)
    l = _unsharp(l)
    a, b = _boost_chroma(a, b)
    l, a, b = _whiten(l, a, b)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def enhance_bw(img):
    img = _prepare(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = (max(gray.shape) // 20) | 1
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    flat = cv2.divide(gray, bg, scale=255)
    flat = _unsharp(flat, amount=0.5)
    block = max(31, (gray.shape[1] // 60) | 1)
    return cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 12)


def enhance(img, mode):
    if mode == ENHANCED:
        return enhance_color(img)
    if mode == BW:
        return enhance_bw(img)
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


def process_capture(frame, norm_corners, split, mode, offset_frac=0.0):
    if norm_corners is not None:
        flat = trim_borders(warp_page(frame, norm_corners))
    else:
        flat = frame
    pages = list(split_spread(flat, offset_frac)) if split else [flat]
    if norm_corners is not None:
        pages = [deskew(p) for p in pages]
    return [enhance(p, mode) for p in pages]