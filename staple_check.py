"""Staple check: a short, thin, dark, straight mark lying alone on blank paper."""
import cv2
import numpy as np


def staple_check(bgr):
    k = 1280.0 / bgr.shape[1]
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=k, fy=k), cv2.COLOR_BGR2GRAY)
    hat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    mask = (hat > 24).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    # staples sit at the top of a sheet: find the paper and search only its top strip
    paper_mask = cv2.morphologyEx((g > 110).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {"state": "ok", "marks": []}
    _, top, _, page_h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    limit = top + 0.12 * page_h
    found = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 20 or y > limit or max(w, h) > 70 or x < 25 or y < 25 \
                or x + w > g.shape[1] - 25 or y + h > g.shape[0] - 25:
            continue
        pts = np.column_stack(np.where(lab[y:y + h, x:x + w] == i)).astype(np.float32)
        (_, _), (a, b), _ = cv2.minAreaRect(pts)
        long_side, short_side = max(a, b) + 1, min(a, b) + 1
        if not (14 <= long_side <= 55 and short_side <= 6 and long_side / short_side >= 3.5):
            continue
        # around the mark there must be plain bright paper (rejects text and pictures)
        box = (slice(y - 22, y + h + 22), slice(x - 22, x + w + 22))
        paper = np.median(g[box])
        busy = (mask[box] > 0) & (lab[box] != i)
        dark = g[box] < paper * 0.6
        if paper > 120 and busy.mean() < 0.04 and dark.mean() < 0.04 and np.mean(np.abs(g[box] - paper) < 25) > 0.93:
            found.append((int(x / k), int(y / k), int(w / k), int(h / k)))
    return {"state": "warn" if found else "ok", "marks": found}


# ---------- ADDED below. The code above is unchanged. ----------
_old_staple_check = staple_check


def _line_kernel(deg, length=15):
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    dx, dy = np.cos(np.radians(deg)) * c, np.sin(np.radians(deg)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def _ends_free(g, level, xx, yy):
    """A staple stops. A sheet edge, shadow or ruled line keeps running past the mark."""
    pts = np.column_stack([xx, yy]).astype(np.float32)
    vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    t = (pts[:, 0] - cx) * vx + (pts[:, 1] - cy) * vy
    for end in (t.min(), t.max()):
        for step in (8, 11, 14):
            x = int(round(cx + vx * (end + np.sign(end - t.mean()) * step)))
            y = int(round(cy + vy * (end + np.sign(end - t.mean()) * step)))
            if 0 <= x < g.shape[1] and 0 <= y < g.shape[0] and abs(float(g[y, x]) - level) > 22:
                return False
    return True


def _metal_marks(bgr):
    """Short straight marks that shine like metal, anywhere on the picture."""
    k = 1280.0 / bgr.shape[1]
    small = cv2.resize(bgr, None, fx=k, fy=k)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
    rect = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    paper = cv2.medianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, rect), 31).astype(np.float32)
    dark = (cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, rect) > np.maximum(18, paper * 0.12)).astype(np.uint8)
    light = (g.astype(np.float32) > paper + 18).astype(np.uint8)
    dark = cv2.morphologyEx(dark | light, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    found = []
    # one angle at a time, so a staple touching words or lines is still cut out on its own
    for deg in range(0, 180, 15):
        lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _line_kernel(deg))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 30 or max(w, h) > 60 or x < 6 or y < 6 or x + w > g.shape[1] - 6 or y + h > g.shape[0] - 6:
                continue
            yy, xx = np.nonzero(lab[y:y + h, x:x + w] == i)
            (_, _), (a, b), _ = cv2.minAreaRect(np.column_stack([xx, yy]).astype(np.float32))
            long_side, short_side = max(a, b) + 1, min(a, b) + 1
            if not (16 <= long_side <= 55 and short_side <= 11 and long_side / short_side >= 3):
                continue
            yy, xx = yy + y, xx + x
            values, level = g[yy, xx].astype(np.float32), float(np.median(paper[yy, xx]))
            if level < 60 or np.median(sat[yy, xx]) > 110:          # not paper, or coloured ink
                continue
            glint = np.mean(values > level + 12)                    # reflection off the wire
            body = np.mean(values < level * 0.65)
            on_wire = np.zeros(g.shape, np.uint8)
            on_wire[yy, xx] = np.where(values < level * 0.65, 1, 0)
            on_wire = cv2.dilate(on_wire, np.ones((7, 7), np.uint8))           # the wire itself
            shine = values > level + 12
            inside = np.mean(on_wire[yy[shine], xx[shine]] > 0) if shine.any() else 0.0
            if glint >= 0.08 and body >= 0.25 and inside >= 0.7 and _ends_free(g, level, xx, yy):
                box = (int(x / k), int(y / k), int(w / k), int(h / k))
                if all(abs(box[0] - f[0]) > 20 / k or abs(box[1] - f[1]) > 20 / k for f in found):
                    found.append(box)
    return found


def _paper_around(bgr, box):
    """A staple lies on paper. The edge of a finger, hand or other object does not."""
    k = 1280.0 / bgr.shape[1]
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=k, fy=k), cv2.COLOR_BGR2GRAY)
    x, y, w, h = (int(round(v * k)) for v in box)
    x0, y0 = max(0, x - 14), max(0, y - 14)
    area = g[y0:y + h + 14, x0:x + w + 14]
    ring = np.ones(area.shape, bool)
    ring[max(0, y - 3 - y0):y + h + 3 - y0, max(0, x - 3 - x0):x + w + 3 - x0] = False
    v = area[ring].astype(np.float32)
    level = float(np.percentile(v, 80))
    plain = np.mean(np.abs(v - level) < 25)                  # paper
    mid = np.mean((v > level * 0.4) & (v < level - 25))      # skin, glove or other object
    return plain >= 0.6 and mid <= 0.15


def staple_check(bgr):
    """Old result first; the metal search can only add marks."""
    old = _old_staple_check(bgr)
    marks = list(old["marks"])
    for m in _metal_marks(bgr):
        if _paper_around(bgr, m) and all(abs(m[0] - o[0]) > 30 or abs(m[1] - o[1]) > 30 for o in marks):
            marks.append(m)
    return {"state": "warn" if marks else "ok", "marks": marks}
# ---- ADDED: ignore "staples" that are only pieces of a ruled line ----
_staple_before_line_filter = staple_check


def _line_beside(part):
    """True when one thin dark line runs right across this piece of the page."""
    if part.shape[0] < 11 or part.shape[1] < 30:
        return False
    rows = part.astype(np.float32).mean(axis=1)          # averaging removes paper grain
    return bool(np.max(np.minimum(rows[:-8], rows[8:]) - rows[4:-4]) > 4)


def staple_check(bgr):
    result = _staple_before_line_filter(bgr)
    old_marks = _old_staple_check(bgr)["marks"]
    k = 1280.0 / bgr.shape[1]
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=k, fy=k), cv2.COLOR_BGR2GRAY)
    marks = []
    for mark in result["marks"]:
        x, y, w, h = [int(v * k) for v in mark]
        if mark in old_marks and w >= 3 * max(h, 1):     # only your old rule needs this filter
            rows = slice(max(y - 7, 0), y + h + 8)
            if (_line_beside(g[rows, max(x - 70, 0):max(x - 6, 0)])
                    and _line_beside(g[rows, x + w + 6:x + w + 70])):
                continue
        marks.append(mark)
    return {"state": "warn" if marks else "ok", "marks": marks}


# ---------- ADDED: ignore marks surrounded by strong colour (inside a photo) ----------
_staple_before_colour_filter = staple_check


def staple_check(bgr):
    result = _staple_before_colour_filter(bgr)
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    pad = max(4, int(bgr.shape[1] * 0.008))
    marks = []
    for mark in result["marks"]:
        x, y, w, h = mark
        ring = sat[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
        if ring.size and np.median(ring) > 100:      # staples lie on white or pale paper
            continue
        marks.append(mark)
    return {"state": "warn" if marks else "ok", "marks": marks}

# ---- ADDED: a staple lying anywhere on the page (old code above is not changed) ----
_staple_before_bare = staple_check


def _bare_staples(bgr):
    """Short solid dark bar with plain pale paper around it."""
    k = 1280.0 / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[..., 1]
    dark = cv2.morphologyEx((g < 115).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    found = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if max(w, h) > 60 or max(w, h) < 14 or x < 20 or y < 20 \
                or x + w > g.shape[1] - 20 or y + h > g.shape[0] - 20:
            continue
        pts = np.column_stack(np.nonzero(lab == i)[::-1]).astype(np.float32)
        (_, _), (a, b), _ = cv2.minAreaRect(pts)
        long_side, short_side = max(a, b) + 1, min(a, b) + 1
        if not (15 <= long_side <= 55 and 3.5 <= short_side <= 11
                and long_side / short_side >= 3 and area >= 0.65 * long_side * short_side):
            continue
        y0, x0 = y - 8, x - 8
        solid = np.count_nonzero((g[y:y + h, x:x + w] < 115) & (lab[y:y + h, x:x + w] == i))
        if solid < 0.75 * long_side * short_side:      # words have gaps, a staple is solid
            continue
        ring = lab[y0:y + h + 8, x0:x + w + 8] != i
        around = g[y0:y + h + 8, x0:x + w + 8][ring]
        if np.median(around) < 150 or np.mean(around < 115) > 0.08 \
                or np.median(sat[y0:y + h + 8, x0:x + w + 8][ring]) > 90:
            continue
        found.append((int(x / k), int(y / k), int(w / k), int(h / k)))
    return found


def staple_check(bgr):
    old = _staple_before_bare(bgr)
    marks = list(old["marks"]) + _bare_staples(bgr)
    return {"state": "warn" if marks else "ok", "marks": marks}


# ---- ADDED: a tilted staple lying over printed letters (old code above is not changed) ----
_staple_before_tilt = staple_check


def _tilted_staples(bgr):
    """A straight dark stroke, at a slant, much longer than any letter stroke."""
    k = 1280.0 / bgr.shape[1]
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    dark = (g < 100).astype(np.uint8)
    found = []
    _, labels, whole, _ = cv2.connectedComponentsWithStats(dark, 8)
    for angle in (20, 25, 30, 35, 40, 140, 145, 150, 155, 160):
        line = np.zeros((31, 31), np.uint8)
        dx, dy = int(9 * np.cos(np.radians(angle))), int(9 * np.sin(np.radians(angle)))
        cv2.line(line, (15 - dx, 15 - dy), (15 + dx, 15 + dy), 1, 1)
        line = line[15 - abs(dy):16 + abs(dy), 15 - abs(dx):16 + abs(dx)]
        kept = cv2.morphologyEx(dark, cv2.MORPH_OPEN, line)
        n, _, stats, _ = cv2.connectedComponentsWithStats(kept, 8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if not (18 <= w <= 55 and 6 <= h <= 45 and area >= 35) or y < 20 or x < 20:
                continue
            ids = labels[y:y + h, x:x + w][kept[y:y + h, x:x + w] > 0]
            if ids.size and max(whole[np.bincount(ids).argmax(), 2:4]) > 90:   # part of a long thread
                continue
            around = g[y - 10:y + h + 10, x - 10:x + w + 10]
            if np.median(around) < 150 or np.mean(around < 100) > 0.2:     # must lie on paper
                continue
            found.append((int(x / k), int(y / k), int(w / k), int(h / k)))
    return found[:1]


def staple_check(bgr):
    old = _staple_before_tilt(bgr)
    marks = list(old["marks"]) or _tilted_staples(bgr)
    return {"state": "warn" if marks else "ok", "marks": marks}
