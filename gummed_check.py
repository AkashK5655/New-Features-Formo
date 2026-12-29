"""Gummed check: a photo or paper stuck at the page edge (it may cover the writing underneath).
Method: learn the colour of the plain page paper, then look for solid, rectangular patches
that differ from it and sit at the page edge. Ink, ruling and handwriting are too thin to count.
Glue itself cannot be seen, so this also warns for a loose sheet lying at the edge."""
import cv2
import numpy as np

SIZE = 960
MIN_AREA, MAX_AREA = 0.008, 0.25     # patch size as a share of the page
EDGE_BAND = 0.08                     # "at the edge" = within 8% of the page's longer side
RECT_FILL = 0.72                     # how well the patch fills its own bounding rectangle
DEV_L, DEV_AB = 8.0, 11.0            # how different from paper (lightness / colour)


def _page_region(gray):
    """Mask of the page: the big bright area (a register on a dark table), else the whole picture."""
    bright = (gray > 0.5 * np.percentile(gray, 85)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    page = np.zeros(gray.shape, np.uint8)
    if cnts:
        big = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(big) > 0.2 * gray.size:
            cv2.fillConvexPoly(page, cv2.convexHull(big), 1)
            return page
    page[:] = 1
    return page


def _paper_model(L, page):
    """Smooth lightness of the plain paper: a tilted plane fitted to the page, ignoring outliers."""
    h, w = L.shape
    yy, xx = np.mgrid[0:h:4, 0:w:4]
    sel = page[::4, ::4] > 0
    A = np.column_stack([xx[sel], yy[sel], np.ones(sel.sum())]).astype(np.float32)
    v = L[::4, ::4][sel]
    keep = np.ones(len(v), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
        res = v - A @ coef
        keep = np.abs(res) < max(6.0, 1.5 * np.std(res[keep]))
    grid = np.mgrid[0:h, 0:w].astype(np.float32)
    return coef[0] * grid[1] + coef[1] * grid[0] + coef[2]


def gummed_check(bgr):
    k = SIZE / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)
    ycc = cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb)
    page = _page_region(gray)
    if page.sum() < 0.2 * page.size:
        return {"state": "ok", "items": []}
    L = cv2.morphologyEx(lab[..., 0], cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # ink removed
    dev_l = np.abs(L - _paper_model(L, page))
    inside = cv2.erode(page, np.ones((29, 29), np.uint8)) > 0        # skip the page's own shaded border
    a0, b0 = np.median(lab[..., 1][inside]), np.median(lab[..., 2][inside])
    dev_ab = np.hypot(lab[..., 1] - a0, lab[..., 2] - b0)
    dist = cv2.distanceTransform(page, cv2.DIST_L2, 5)                            # distance to page edge
    ys, xs = np.nonzero(page)
    longer = max(xs.max() - xs.min(), ys.max() - ys.min())
    skin = cv2.inRange(ycc, (50, 140, 80), (235, 175, 125))
    items = []
    # two passes: a strict one isolates strong patches (photos); a loose one finds pale paper
    for t_l, t_ab in ((26.0, 26.0), (DEV_L, DEV_AB)):
        mask = (((dev_l > t_l) | (dev_ab > t_ab)) & inside).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))   # thin ink is gone
        n, lab_id, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if not MIN_AREA * page.sum() <= area <= MAX_AREA * page.sum():
                continue
            blob = lab_id == i
            pts = np.column_stack(np.nonzero(blob)[::-1]).astype(np.float32)
            (_, _), (a, b), _ = cv2.minAreaRect(pts)
            if area / max(a * b, 1.0) < RECT_FILL or min(a, b) < 70:
                continue
            if np.mean(skin[blob] > 0) > 0.7:                 # a finger or hand, not a photo or paper
                continue
            box = (int(x / k), int(y / k), int(w / k), int(h / k))
            if dist[blob].min() <= EDGE_BAND * longer and all(abs(box[0] - o[0]) > 40 or abs(box[1] - o[1]) > 40 for o in items):
                items.append(box)
    return {"state": "warn" if items else "ok", "items": items}


# ---- added below: the fold shadow is not a gummed paper (old code above is not changed) ----
_old_gummed_check = gummed_check


def gummed_check(bgr):
    old = _old_gummed_check(bgr)
    w = bgr.shape[1]
    items = [b for b in old["items"] if not 0.45 < (b[0] + b[2] / 2) / w < 0.55]
    return {"state": "warn" if items else "ok", "items": items}


# ---- ADDED: warn only when the photo/paper is over the written part (old code above is not changed) ----
_gummed_before_writing = gummed_check


def _hides_writing(bgr, item):
    k = 960.0 / bgr.shape[1]
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    x, y, w, h = [int(v * k) for v in item]
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 25)
    ink[max(y - 8, 0):y + h + 8, max(x - 8, 0):x + w + 8] = 0           # not the photo itself
    n, _, stats, cent = cv2.connectedComponentsWithStats(ink, 8)
    sw, sh, area = stats[:, 2], stats[:, 3], stats[:, 4]
    text = (sh >= 5) & (sh <= 22) & (sw >= 3) & (sw <= 40) & (area >= 10)
    text[0] = False
    left_page = x + w / 2 < g.shape[1] / 2
    text &= (cent[:, 0] < g.shape[1] / 2) == left_page
    if text.sum() < 20:
        return False                                                    # this page has no writing
    x1, x2 = np.percentile(cent[text, 0], (1, 99))
    y1, y2 = np.percentile(cent[text, 1], (1, 99))
    over = max(0, min(x + w, x2) - max(x, x1)) * max(0, min(y + h, y2) - max(y, y1))
    return over > 0.12 * w * h


def gummed_check(bgr):
    old = _gummed_before_writing(bgr)
    items = [b for b in old["items"] if _hides_writing(bgr, b)]
    return {"state": "warn" if items else "ok", "items": items}


# ---- ADDED: pale paper or a photo whose colour differs only a little (old code above is not changed) ----
_gummed_before_tint = gummed_check


def _tint_patches(bgr):
    k = SIZE / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)
    page = _page_region(gray)
    if page.sum() < 0.2 * page.size:
        return []
    inside = cv2.erode(page, np.ones((21, 21), np.uint8)) > 0
    a0, b0 = np.median(lab[..., 1][inside]), np.median(lab[..., 2][inside])
    L = cv2.morphologyEx(lab[..., 0], cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # ink removed
    colour = np.hypot(lab[..., 1] - a0, lab[..., 2] - b0) > 5.5
    mask = ((colour | (np.abs(L - _paper_model(L, page)) > 26)) & inside).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    dist = cv2.distanceTransform(page, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(page)
    longer = max(xs.max() - xs.min(), ys.max() - ys.min())
    skin = cv2.inRange(cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb), (50, 140, 80), (235, 175, 125))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    found = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not MIN_AREA * page.sum() <= area <= MAX_AREA * page.sum():
            continue
        blob = labels == i
        pts = np.column_stack(np.nonzero(blob)[::-1]).astype(np.float32)
        a, b = cv2.minAreaRect(pts)[1]
        if area / max(a * b, 1.0) < 0.8 or min(a, b) < 65:
            continue
        if np.mean(skin[blob] > 0) > 0.6 or dist[blob].min() > EDGE_BAND * longer:
            continue
        found.append((int(x / k), int(y / k), int(w / k), int(h / k)))
    return found


def _covers_lines(bgr, box):
    """A real paper or photo hides the ruled lines. A stain or colour change does not."""
    k = SIZE / bgr.shape[1]
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    x, y, w, h = [int(v * k) for v in box]
    part = g[y + h // 8:y + h - h // 8, x + w // 8:x + w - w // 8]
    ink = cv2.adaptiveThreshold(part, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 35), np.uint8))
    return np.count_nonzero(lines.mean(axis=1) > 0.75 * 255) <= 2


def gummed_check(bgr):
    old = _gummed_before_tint(bgr)
    items = list(old["items"])
    for box in _tint_patches(bgr):
        if _covers_lines(bgr, box) and _hides_writing(bgr, box) and all(abs(box[0] - o[0]) > 60 or abs(box[1] - o[1]) > 60 for o in items):
            items.append(box)
    return {"state": "warn" if items else "ok", "items": items}
# ---- ADDED: a colour photo with dark or pale parts inside it (old code above is not changed) ----
_gummed_before_photo = gummed_check


def _photo_patches(bgr):
    k = SIZE / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    page = _page_region(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY))
    a0, b0 = np.median(lab[..., 1][page > 0]), np.median(lab[..., 2][page > 0])
    mask = ((np.hypot(lab[..., 1] - a0, lab[..., 2] - b0) > 26) & (page > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    skin = cv2.inRange(cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb), (50, 140, 80), (235, 175, 125))
    found = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        hull = cv2.convexHull(c)                              # fills the gaps inside the photo
        area = cv2.contourArea(hull)
        a, b = cv2.minAreaRect(hull)[1]
        if not MIN_AREA * page.sum() <= area <= MAX_AREA * page.sum() or min(a, b) < 70:
            continue
        x, y, w, h = cv2.boundingRect(hull)
        edge = EDGE_BAND * max(s.shape[:2])
        at_edge = x < edge or y < edge or x + w > s.shape[1] - edge or y + h > s.shape[0] - edge
        if area / (a * b) < 0.85 or not at_edge or np.mean(skin[y:y + h, x:x + w] > 0) > 0.6:
            continue
        found.append((int(x / k), int(y / k), int(w / k), int(h / k)))
    return found


def gummed_check(bgr):
    old = _gummed_before_photo(bgr)
    items = list(old["items"])
    for box in _photo_patches(bgr):
        if _covers_lines(bgr, box) and _hides_writing(bgr, box) and not any(
                abs(box[0] - o[0]) < 60 and abs(box[1] - o[1]) < 60 for o in items):
            items.append(box)
    return {"state": "warn" if items else "ok", "items": items}
# ---- ADDED: warn for every colour photo at the edge (delete to go back) ----
_gummed_before_any_photo = gummed_check


def gummed_check(bgr):
    old = _gummed_before_any_photo(bgr)
    items = list(old["items"]) or _photo_patches(bgr)
    return {"state": "warn" if items else "ok", "items": items}