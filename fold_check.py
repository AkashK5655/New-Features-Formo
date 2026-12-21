"""
fold_check.py - problem 2: pages folded improperly (turned corners, folded edges).

Classic image processing, no AI:
  1. Find the paper: bright area on the darker table (Otsu threshold), joined into one shape.
  2. Fit the tightest rectangle round it and straighten it.
  3. A clean page fills all four corners and all four edges of that rectangle.
     A turned-down corner or a folded edge leaves a bite missing there.

fold_check(bgr) returns None when it cannot judge, else a dict:
    state    "ok" | "warn"
    where    e.g. "bottom right corner", "left edge"   (empty when ok)
    corners  fill of the four corners, 1.0 = full  (TL, TR, BR, BL)
    edges    fill of the four edges, 1.0 = full     (top, right, bottom, left)
"""
import cv2
import numpy as np

W, H = 480, 360
CORNER_FRAC = 0.12          # corner test triangle: 12% of the width / height
CORNER_WARN = 0.65          # less than 65% of the corner is paper -> folded corner
EDGE_DEPTH = 0.06           # edge strip: 6% deep
EDGE_WARN = 0.72            # less than 72% of the edge strip is paper -> folded edge
CORNER_NAMES = ["top left corner", "top right corner", "bottom right corner", "bottom left corner"]
EDGE_NAMES = ["top edge", "right edge", "bottom edge", "left edge"]


def _paper_mask(bgr):
    h, w = bgr.shape[:2]
    s = 480.0 / max(h, w)
    small = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (g > max(t, 100)).astype(np.uint8) * 255
    # Paper running off the edge of the picture is a framing matter, not a fold.
    strip = 6
    touch = sum([mask[:strip, :].mean() > 255 * 0.25, mask[-strip:, :].mean() > 255 * 0.25,
                 mask[:, :strip].mean() > 255 * 0.25, mask[:, -strip:].mean() > 255 * 0.25])
    mask[:3, :] = mask[-3:, :] = 0                                  # picture rim is never paper
    mask[:, :3] = mask[:, -3:] = 0
    _paper_mask.touch = int(touch)
    k = max(5, int(small.shape[1] * 0.12)) | 1                      # bridge the book gutter
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask


def _line(p, q):
    a, b = q[1] - p[1], p[0] - q[0]
    return a, b, a * p[0] + b * p[1]


def _quad_from_long_edges(hull, shape):
    """Page outline as 4 corners made from the 4 longest straight edges, so a tilted or
    perspective page (a trapezoid) is a clean quadrilateral, while a turned corner (a short
    diagonal edge) is NOT used and so shows up as a missing bite. None if unsure."""
    peri = cv2.arcLength(hull, True)
    poly = cv2.approxPolyDP(hull, 0.012 * peri, True).reshape(-1, 2).astype(np.float64)
    n = len(poly)
    if n < 4:
        return None
    lens = [np.linalg.norm(poly[(i + 1) % n] - poly[i]) for i in range(n)]
    idx = sorted(np.argsort(lens)[-4:])                             # 4 longest edges, in order
    lines = [_line(poly[i], poly[(i + 1) % n]) for i in idx]
    pts = []
    for k in range(4):
        a1, b1, c1 = lines[k]
        a2, b2, c2 = lines[(k + 1) % 4]
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-6:
            return None
        pts.append(((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det))
    pts = np.array(pts, np.float32)                                 # order of the edges
    ih, iw = shape
    if (pts[:, 0].min() < -0.2 * iw or pts[:, 0].max() > 1.2 * iw or
            pts[:, 1].min() < -0.2 * ih or pts[:, 1].max() > 1.2 * ih):
        return None
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]                                     # TL, TR, BR, BL


def _rectified(mask):
    """Straighten the biggest paper shape inside its tightest rectangle. None if unsure."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    ih, iw = mask.shape
    big = [c for c in cnts if cv2.contourArea(c) > 0.08 * ih * iw]
    if not big:
        return None
    hull = cv2.convexHull(np.vstack(big))
    if cv2.contourArea(hull) > 0.92 * ih * iw:                      # page fills the frame
        return None
    box = _quad_from_long_edges(hull, mask.shape)
    if box is None:
        box = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
        c = box.mean(axis=0)
        ang = np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0])
        box = box[np.argsort(ang)]                                  # TL, TR, BR, BL
    if np.linalg.norm(box[1] - box[0]) < np.linalg.norm(box[3] - box[0]):
        box = np.roll(box, -1, axis=0)                              # make the long side the top
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(box, dst)
    return cv2.warpPerspective(mask, M, (W, H), flags=cv2.INTER_NEAREST) > 0


def _tri_fill(r, corner):
    tw, th = int(W * CORNER_FRAC), int(H * CORNER_FRAC)
    yy, xx = np.mgrid[0:th, 0:tw]
    tri = (xx / tw + yy / th) < 1.0                                 # triangle at the top-left
    if corner in (1, 2):
        tri = tri[:, ::-1]
    if corner in (2, 3):
        tri = tri[::-1, :]
    ys = slice(0, th) if corner in (0, 1) else slice(H - th, H)
    xs = slice(0, tw) if corner in (0, 3) else slice(W - tw, W)
    return float(r[ys, xs][tri].mean())


def fold_check(bgr):
    mask = _paper_mask(bgr)
    if _paper_mask.touch >= 1:                    # page is cut off by the picture: cannot judge
        return None
    r = _rectified(mask)
    if r is None:
        return None
    corners = [_tri_fill(r, i) for i in range(4)]
    d_h, d_w = int(H * EDGE_DEPTH), int(W * EDGE_DEPTH)
    mid_x = slice(int(W * 0.15), int(W * 0.85))
    mid_y = slice(int(H * 0.15), int(H * 0.85))
    edges = [float(r[:d_h, mid_x].mean()), float(r[mid_y, W - d_w:].mean()),
             float(r[H - d_h:, mid_x].mean()), float(r[mid_y, :d_w].mean())]
    bad = [CORNER_NAMES[i] for i, v in enumerate(corners) if v < CORNER_WARN]
    bad += [EDGE_NAMES[i] for i, v in enumerate(edges) if v < EDGE_WARN]
    # A real turned corner / folded edge gives exactly ONE bite. Several at once means an odd
    # outline (two sheets lying side by side, a stapled sheet, a tilt): do not trust it.
    if len(bad) != 1:
        bad = []
    return {"state": "warn" if bad else "ok", "where": ", ".join(bad),
            "corners": corners, "edges": edges}