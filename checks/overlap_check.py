"""Overlap check: a second sheet (A4, certificate, brochure) lying on top of the page.
A sheet on a page leaves two straight edges that meet in a corner, with paper on BOTH
sides but a different colour or shade on each side. Printed table lines and ruling have
the same paper on both sides, and the page's own border has the dark table outside it."""
import cv2
import numpy as np

STEP_MIN = 7.0        # colour difference (Lab) across a real sheet edge
SHADOW = 3.0          # a sheet casts a thin shadow beside its edge (grey levels darker)
SHADOW_SHARE = 0.4
GAP, MIN_LEN = 12, 0.14   # Hough gap, and shortest edge as a share of the picture width


def _step(lab, gray, paper, p1, p2):
    """Median colour change across the segment, and whether paper lies on both sides."""
    h, w = gray.shape
    d = np.array(p2, np.float32) - np.array(p1, np.float32)
    length = float(np.hypot(*d))
    d /= length
    n = np.array([-d[1], d[0]])
    diffs, paper_both, dark = [], 0, 0
    for t in np.linspace(0.1, 0.9, max(6, int(length / 8))):
        c = np.array(p1, np.float32) + d * length * t
        sides = []
        for sgn in (-1, 1):
            pts = [(c + sgn * n * o) for o in (7, 10, 13)]
            if any(not (0 <= q[0] < w and 0 <= q[1] < h) for q in pts):
                break
            sides.append((np.mean([lab[int(q[1]), int(q[0])] for q in pts], axis=0),
                          np.mean([gray[int(q[1]), int(q[0])] for q in pts])))
        if len(sides) < 2:
            continue
        diffs.append(float(np.linalg.norm(sides[0][0] - sides[1][0])))
        near = [np.mean([gray[int(q[1]), int(q[0])] for q in (c + sgn * n * o for o in (2, 3, 4))
                         if 0 <= q[0] < w and 0 <= q[1] < h] or [255]) for sgn in (-1, 1)]
        dark += min(near) < min(sides[0][1], sides[1][1]) - SHADOW
        paper_both += min(sides[0][1], sides[1][1]) > 0.75 * paper
    if len(diffs) < 5:
        return 0.0, 0.0, 0.0
    return float(np.mean(np.array(diffs) > STEP_MIN)), paper_both / len(diffs), dark / len(diffs)


def overlap_check(bgr):
    k = 960.0 / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2LAB), (7, 7), 0).astype(np.float32)
    paper = float(np.percentile(gray, 85))
    if paper < 80:
        return {"state": "ok", "edges": []}
    clean = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(clean, 12, 36), np.ones((3, 3), np.uint8))   # print and ruling removed
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, 70, minLineLength=int(MIN_LEN * s.shape[1]),
                            maxLineGap=GAP)
    sheet_edges = []
    for x1, y1, x2, y2 in (found.reshape(-1, 4) if found is not None else []):
        edge_share, paper_share, shadow_share = _step(lab, gray, paper, (x1, y1), (x2, y2))
        if edge_share >= 0.7 and paper_share >= 0.8:
            sheet_edges.append((x1, y1, x2, y2, shadow_share))
    corners = []
    for i, a in enumerate(sheet_edges):
        for b in sheet_edges[i + 1:]:
            ang = abs(np.degrees(np.arctan2(a[3] - a[1], a[2] - a[0]) -
                                 np.arctan2(b[3] - b[1], b[2] - b[0]))) % 180
            if not 60 <= ang <= 120:
                continue
            near = min(np.hypot(p[0] - q[0], p[1] - q[1])
                       for p in ((a[0], a[1]), (a[2], a[3])) for q in ((b[0], b[1]), (b[2], b[3])))
            if near <= 30 and max(a[4], b[4]) >= SHADOW_SHARE:   # a sheet casts a shadow on at least one side
                corners.append((int(a[0] / k), int(a[1] / k)))
    return {"state": "warn" if corners else "ok", "edges": corners}