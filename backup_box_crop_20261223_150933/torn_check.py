"""Torn / rolled page check (problem 11).

1. Torn or folded-in edge: the outline of the paper should be four straight sides.
   A place where a side dips inward means a part is missing, torn or folded over.
2. Rolled edge: near the left or right edge, a long upright paper edge with its own shadow
   that starts or stops inside the page (ruled lines run almost the whole height)."""
import cv2
import numpy as np

W = 960


def _page_mask(g):
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.2 * g.size:
        return None
    return (lab == i).astype(np.uint8)


def _dips(edge, sign, depth):
    """edge: position of the paper border along one side. sign +1: inward means larger.
    Returns (start, end) of the longest run that dips inward from a straight line."""
    t = np.arange(len(edge), dtype=np.float32)
    use = np.ones(len(edge), bool)
    for _ in range(5):                                   # straight line, ignoring the damage
        a, b = np.polyfit(t[use], edge[use], 1)
        res = (edge - (a * t + b)) * sign
        use = np.abs(res) < max(2.0, 1.5 * float(np.median(np.abs(res))))
        if use.sum() < 20:
            return None
    bad = np.concatenate([[0], (res > depth).astype(np.int8), [0]])
    starts, ends = np.where(np.diff(bad) == 1)[0], np.where(np.diff(bad) == -1)[0]
    runs = [(s, e) for s, e in zip(starts, ends) if e - s >= 12]
    return max(runs, key=lambda r: r[1] - r[0]) if runs else None


def _torn(mask):
    x, y, w, h = cv2.boundingRect(mask)
    part = mask[y:y + h, x:x + w] > 0
    skip_x, skip_y = max(3, w // 100), max(3, h // 100)     # corners are never perfectly sharp
    cols, rows = part[:, skip_x:w - skip_x], part[skip_y:h - skip_y]
    sides = {
        "top": (cols.argmax(0), 1, h),
        "bottom": (h - 1 - cols[::-1].argmax(0), -1, h),
        "left": (rows.argmax(1), 1, w),
        "right": (w - 1 - rows[:, ::-1].argmax(1), -1, w),
    }
    found = []
    for name, (edge, sign, size) in sides.items():
        if _dips(edge.astype(np.float32), sign, max(6.0, 0.012 * size)):
            found.append(name)
    return found


def _rolled(g, sat, mask):
    x, y, w, h = cv2.boundingRect(mask)
    page = cv2.GaussianBlur(g[y:y + h, x:x + w], (3, 3), 0)
    edge = (np.abs(cv2.Sobel(page, cv2.CV_32F, 1, 0)) > 45).astype(np.uint8)
    edge = cv2.dilate(edge, np.ones((1, 3), np.uint8))
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    edge = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((45, 1), np.uint8))   # drops writing
    n, _, stats, _ = cv2.connectedComponentsWithStats(edge, 8)
    for i in range(1, n):
        ex, ey, ew, eh, _ = stats[i]
        cx = (ex + ew / 2) / w
        near_side = 0.015 < cx < 0.2 or 0.8 < cx < 0.985
        stops_inside = ey > 0.04 * h or ey + eh < 0.96 * h
        beside = sat[y + ey:y + ey + eh, max(x + ex - 45, 0):x + ex + ew + 45]
        if np.mean(beside > 90) > 0.12:                    # a coloured photo, not rolled paper
            continue
        if near_side and stops_inside and 0.26 * h <= eh <= 0.85 * h:
            return True
    return False


def torn_check(bgr):
    k = W / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    mask = _page_mask(g)
    if mask is None:
        return {"state": "ok", "where": []}
    where = _torn(mask)
    if _rolled(g, cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[..., 1], mask):
        where.append("rolled edge")
    return {"state": "warn" if where else "ok", "where": where}


# ---- added below: fewer false warnings (old code above is not changed) ----
_old_torn_check = torn_check


def torn_check(bgr):
    old = _old_torn_check(bgr)
    if old["state"] != "warn":
        return old
    k = W / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    mask = _page_mask(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY))
    # cut off thin things sticking out of the page (finger, thread)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((81, 81), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not mask.any():
        return old
    x, y, w, h = cv2.boundingRect(mask)
    part = mask[y:y + h, x:x + w] > 0
    skip = max(3, w // 100)
    cols = part[:, skip:w - skip]
    # a tear must be seen both before and after the cut ("rolled edge" is not used now)
    where = [n for n in _torn(mask) if n in old["where"]]
    for name, edge, sign in (("top", cols.argmax(0), 1),
                             ("bottom", h - 1 - cols[::-1].argmax(0), -1)):
        run = _dips(edge.astype(np.float32), sign, max(6.0, 0.012 * h))
        if name in where and run and 0.43 < (skip + sum(run) / 2) / w < 0.57:
            where.remove(name)   # this dip is the centre fold, not a tear
    return {"state": "warn" if where else "ok", "where": where}
# ---- ADDED: allow curved page edges, ignore shallow dips ----
def _dips(edge, sign, depth):
    depth = depth * 1.5                                  # shallow dips are ignored
    t = np.linspace(-1, 1, len(edge))
    use = np.ones(len(edge), bool)
    for _ in range(5):
        curve = np.polyfit(t[use], edge[use], 2)         # gentle curve, not a straight line
        res = (edge - np.polyval(curve, t)) * sign
        use = np.abs(res) < max(2.0, 1.5 * float(np.median(np.abs(res))))
        if use.sum() < 20:
            return None
    bad = np.concatenate([[0], (res > depth).astype(np.int8), [0]])
    starts, ends = np.where(np.diff(bad) == 1)[0], np.where(np.diff(bad) == -1)[0]
    runs = [(s, e) for s, e in zip(starts, ends) if e - s >= 12]
    return max(runs, key=lambda r: r[1] - r[0]) if runs else None


_torn_before_print = torn_check


def torn_check(bgr):
    result = _torn_before_print(bgr)
    if result["state"] == "warn":
        print("torn warning on:", result["where"])
    return result
# ---- ADDED: check for tears only when a dark table shows around the page ----
_torn_before_table = torn_check


def torn_check(bgr):
    k = W / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    mask = _page_mask(g)
    if mask is None or mask.all() \
            or np.median(g[mask == 0]) > 0.6 * np.median(g[mask > 0]):
        return {"state": "ok", "where": []}
    return _torn_before_table(bgr)