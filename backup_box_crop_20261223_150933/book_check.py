"""
book_check.py - live check of the book centre (the fold between two pages).

Problem 1 in the problem list: the pages are glued into the cover, so the book cannot
be opened flat. The centre falls into a deep, dark fold and words near the middle are
cut off or hidden.

What we measure (classic image processing, no AI):
  The paper brightness of every column across the spread. A flat book is the same
  brightness all the way across. A book that curves into the fold gets a dark band in
  the middle. Depth = how much darker the middle is than the pages beside it.

book_check(bgr, corners=None, offset_frac=0.0) returns None when it cannot judge
(for example a single portrait page), otherwise a dict:
    state    "ok" | "warn" | "bad"
    text     one plain-English line for the screen
    fix      one short line telling the operator what to do (empty when ok)
    depth    0.0 = flat ... 1.0 = black
    width    how wide the shadow is, as a share of the spread width
    score    0-100 for a bar (100 = flat)
"""
import cv2
import numpy as np

SHOW_W, SHOW_H = 480, 360
DEPTH_WARN = 0.15          # centre 15% darker than the pages -> warn
DEPTH_BAD = 0.30           # 30% darker -> deep fold
MIN_ASPECT = 0.9           # a spread is wider than tall; a single portrait page is skipped

POPUP = ("Problem:  The book centre is in a deep fold, so words in the middle may be hidden.\n\n"
         "Solution:  Rest the book in a V-shaped cradle and light both sides. "
         "Do not press it flat.")


def _spread(bgr, corners):
    """Return the spread as a grey 480x360 picture, or None if it is not a spread."""
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if corners is None:
        return cv2.resize(g, (SHOW_W, SHOW_H), interpolation=cv2.INTER_AREA)
    pts = (np.asarray(corners, np.float32) * np.array([w, h], np.float32)).astype(np.float32)
    top = np.linalg.norm(pts[1] - pts[0])
    side = np.linalg.norm(pts[3] - pts[0])
    if side < 1 or top / side < MIN_ASPECT:
        return None
    dst = np.array([[0, 0], [SHOW_W - 1, 0], [SHOW_W - 1, SHOW_H - 1], [0, SHOW_H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(g, M, (SHOW_W, SHOW_H), flags=cv2.INTER_AREA)


def measure(g, offset_frac=0.0):
    """g: grey spread picture. Returns (depth, width)."""
    H, W = g.shape
    band = g[int(H * 0.10):int(H * 0.90)]
    prof = np.percentile(band, 80, axis=0).astype(np.float32)       # paper level, ink ignored
    k = max(3, int(W * 0.025)) | 1
    prof = cv2.blur(prof.reshape(1, -1), (k, 1)).ravel()
    cx = int(W * (0.5 + offset_frac))
    def seg(a, b):
        a, b = max(0, int(a)), min(W, int(b))
        return prof[a:b]
    flank = np.concatenate([seg(cx - 0.40 * W, cx - 0.15 * W), seg(cx + 0.15 * W, cx + 0.40 * W)])
    if flank.size < 20:
        return 0.0, 0.0
    ref = float(np.median(flank))
    if ref < 60:                                                     # nothing like paper here
        return 0.0, 0.0
    mid = seg(cx - 0.12 * W, cx + 0.12 * W)
    depth = float(np.clip(1.0 - mid.min() / ref, 0.0, 1.0))
    wide = seg(cx - 0.25 * W, cx + 0.25 * W)
    width = float((wide < ref * (1.0 - depth * 0.5)).mean() * 0.5) if depth > 0.05 else 0.0
    return depth, width


def book_check(bgr, corners=None, offset_frac=0.0):
    g = _spread(bgr, corners)
    if g is None:
        return None
    depth, width = measure(g, offset_frac)
    score = float(np.clip(100.0 * (1.0 - depth / DEPTH_BAD * 0.7), 0, 100))
    if depth >= DEPTH_BAD:
        state, score = "bad", min(score, 35.0)
        text = "Book centre: deep fold - words in the middle may be hidden"
        fix = ""
    elif depth >= DEPTH_WARN:
        state, score = "warn", min(max(score, 40.0), 75.0)
        text = "Book centre: curving into the fold - middle words may be cut"
        fix = ""
    else:
        state, score = "ok", max(score, 90.0)
        text, fix = "Book centre: flat enough", ""
    return {"state": state, "text": text, "fix": fix, "depth": depth,
            "width": width, "score": score}


# ---------- ADDED: whole-page scan. The code above is unchanged. ----------
_old_book_check = book_check


def _whole_page(bgr, corners):
    """Grey picture of the page only: from corners, else the largest bright area."""
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if corners is not None:
        pts = np.asarray(corners, np.float32) * np.array([w, h], np.float32)
        dst = np.float32([[0, 0], [SHOW_W - 1, 0], [SHOW_W - 1, SHOW_H - 1], [0, SHOW_H - 1]])
        M = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
        return cv2.warpPerspective(g, M, (SHOW_W, SHOW_H))
    _, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:
        x, y, bw, bh, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        if bw * bh > 0.2 * w * h:
            g = g[y:y + bh, x:x + bw]
    return cv2.resize(g, (SHOW_W, SHOW_H), interpolation=cv2.INTER_AREA)


def _scan(g):
    """Darkest full-height column anywhere on the page, compared with the paper."""
    band = g[int(SHOW_H * 0.10):int(SHOW_H * 0.90)]
    prof = np.percentile(band, 80, axis=0).astype(np.float32)
    prof = cv2.blur(prof.reshape(1, -1), (13, 1)).ravel()[10:-10]
    ref = float(np.percentile(prof, 75))
    return 0.0 if ref < 60 else float(np.clip(1.0 - prof.min() / ref, 0.0, 1.0))


def book_check(bgr, corners=None, offset_frac=0.0):
    """Returns the worse of the old centre check and the whole-page scan."""
    old = _old_book_check(bgr, corners, offset_frac)
    depth = _scan(_whole_page(bgr, corners))
    if depth < DEPTH_WARN or (old is not None and old["depth"] >= depth):
        if old is not None:
            return old
    bad, warn = depth >= DEPTH_BAD, depth >= DEPTH_WARN
    state = "bad" if bad else "warn" if warn else "ok"
    score = float(np.clip(100.0 * (1.0 - depth / DEPTH_BAD * 0.7), 0, 100))
    score = min(score, 35.0) if bad else min(max(score, 40.0), 75.0) if warn else max(score, 90.0)
    text = ("Book page: deep fold - words may be hidden" if bad else
            "Book page: curving into a fold - words may be cut" if warn else
            "Book page: flat enough")
    return {"state": state, "text": text, "fix": "", "depth": depth,
            "width": old["width"] if old else 0.0, "score": score}


# ---------- ADDED: thin crease line (words lost in the fold, almost no shadow) ----------
CREASE_DIP = 0.012          # line at least 1.2% darker than the paper right beside it
CREASE_STRIPS = 7           # must show in 7 of 8 height strips, the top one included
_shadow_book_check = book_check


def _crease(g):
    """True when one thin, faint, near-upright line runs down the whole page."""
    strips = []
    for part in np.array_split(g.astype(np.float32), 8):
        prof = np.percentile(part, 70, axis=0).astype(np.float32)
        pad = np.pad(prof, 12, mode="edge")
        base = np.median(np.lib.stride_tricks.sliding_window_view(pad, 25), axis=1)
        strips.append((base - prof) / np.maximum(base, 60))
    for x in range(int(SHOW_W * 0.15), int(SHOW_W * 0.85)):
        hits = [s[x - 5:x + 6].max() > CREASE_DIP for s in strips]
        if hits[0] and sum(hits) >= CREASE_STRIPS:
            return True
    return False


def book_check(bgr, corners=None, offset_frac=0.0):
    """Shadow checks first. If they say ok, also look for a crease line."""
    result = _shadow_book_check(bgr, corners, offset_frac)
    if result["state"] == "ok" and _crease(_whole_page(bgr, corners)):
        result = dict(result, state="warn", score=70.0,
                      text="Book centre: crease line - words in the fold may be hidden")
    return result

# ---------- ADDED: ruled column lines are not a crease. The code above is unchanged. ----------
_crease_before_ruled_filter = _crease


def _crease(g):
    """A crease is one line (or two close together). A ruled register has several, spread out."""
    if not _crease_before_ruled_filter(g):
        return False
    strips = []
    for part in np.array_split(g.astype(np.float32), 8):
        prof = np.percentile(part, 70, axis=0).astype(np.float32)
        pad = np.pad(prof, 12, mode="edge")
        base = np.median(np.lib.stride_tricks.sliding_window_view(pad, 25), axis=1)
        strips.append((base - prof) / np.maximum(base, 60))
    lines, last = 0, -100
    for x in range(int(SHOW_W * 0.04), int(SHOW_W * 0.96)):
        if sum(s[x - 5:x + 6].max() > CREASE_DIP for s in strips) >= CREASE_STRIPS:
            if x - last > 20:                  # a new line, well away from the previous one
                lines += 1
            last = x
    return lines < 3