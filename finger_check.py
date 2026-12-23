"""Finger check: a skin-coloured shape coming in from the picture edge, next to print."""
import cv2
import numpy as np


def finger_check(bgr):
    k = 640.0 / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    ycc = cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycc, (50, 140, 80), (235, 175, 125))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    gray = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    paper = (gray > 140).astype(np.uint8)
    inner = cv2.erode(cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)),
                      np.ones((7, 7), np.uint8))
    edges = cv2.Canny(gray, 60, 150)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(skin, 8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        from_outside = x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3
        if not from_outside or not 500 <= area <= 0.15 * w * h:
            continue
        blob = (lab == i).astype(np.uint8)
        ring = (cv2.dilate(blob, np.ones((41, 41), np.uint8)) > 0) & (blob == 0) & (inner > 0)
        if ring.sum() > 200 and (edges[ring] > 0).mean() > 0.04:      # print beside the finger
            return {"state": "warn"}
    return {"state": "ok"}


# ---------- ADDED below. The code above is unchanged. ----------
_old_finger_check = finger_check
PRINT_INSIDE = 0.08      # more edges than this inside the shape = printed picture, not skin


def _smooth_skin_at_edge(bgr):
    """True when a skin shape from the picture edge is plain inside, as a finger is."""
    k = 640.0 / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    skin = cv2.inRange(cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb), (50, 140, 80), (235, 175, 125))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    edges = cv2.Canny(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), 60, 150)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(skin, 8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        from_outside = x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3
        if not from_outside or not 500 <= area <= 0.15 * w * h:
            continue
        core = cv2.erode((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if core.any() and (edges[core] > 0).mean() <= PRINT_INSIDE:
            return True
    return False


def finger_check(bgr):
    """The old check, then drop the warning if the shape has print inside it."""
    old = _old_finger_check(bgr)
    if old["state"] == "warn" and not _smooth_skin_at_edge(bgr):
        return {"state": "ok"}
    return old


# ---------- ADDED: compare with the paper colour (blank margin, coloured paper, warm light) ----------
_first_finger_check = finger_check


def _finger_on_paper(bgr):
    """A plain, warm-coloured shape unlike the paper, coming from the picture edge onto the page."""
    k = 640.0 / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    gray = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    bright = gray > max(100, np.percentile(gray, 75) * 0.8)
    if bright.mean() < 0.15:
        return False
    paper = np.median(lab[bright], axis=0)
    unlike = np.linalg.norm(lab - paper, axis=2)
    # the page: the largest area of paper colour, with its notches filled
    sheet = cv2.morphologyEx((unlike < 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    page = np.zeros_like(sheet)
    cv2.fillConvexPoly(page, cv2.convexHull(max(cnts, key=cv2.contourArea)), 1)
    hue, sat = hsv[..., 0], hsv[..., 1]
    warm = ((hue <= 25) | (hue >= 165)) & (sat > 45) & (gray > 60)
    shape = cv2.morphologyEx((warm & (unlike > 15)).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((17, 17), np.uint8))
    edges = cv2.Canny(gray, 60, 150)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(shape, 8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        from_outside = x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3
        if not from_outside or not 700 <= area <= 0.15 * w * h:
            continue
        blob = ids == i
        core = cv2.erode(blob.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if (blob & (page > 0)).sum() > 300 and (edges[core] > 0).mean() <= PRINT_INSIDE:
            return True
    return False


def finger_check(bgr):
    """The checks above first. This one can only add a warning."""
    result = _first_finger_check(bgr)
    if result["state"] == "ok" and _finger_on_paper(bgr):
        return {"state": "warn"}
    return result
# ---- ADDED: skip strongly coloured pages ----
_finger_before_colour = finger_check


def finger_check(bgr, *args):
    h, w = bgr.shape[:2]
    middle = bgr[h // 4:3 * h // 4, w // 4:3 * w // 4]
    if np.median(cv2.cvtColor(middle, cv2.COLOR_BGR2HSV)[..., 1]) > 80:
        return {"state": "ok"}
    return _finger_before_colour(bgr, *args)