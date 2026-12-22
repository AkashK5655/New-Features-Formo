"""Thread check: pages tied together with a thread (any colour) through a punched hole.
Looks for a small, round, lone hole near the edge of the sheet, then checks whether thread
touches the rim of the hole: colourful or dark pixels, or a bundle of fine strands, where
plain paper should be. Text, printed dots and an empty punched hole do not count."""
import cv2
import numpy as np

SIZE = 640
EDGE_BAND = 0.16            # the hole must be within 16% of the page size from an edge
HOLE_R = (3, 14)            # hole radius in pixels at width 640
THREAD_SHARE = 0.14         # fine strands: share of the ring that must look like thread
NEAR_SHARE = 0.12           # coloured or dark thread touching the hole's rim


def _page(gray):
    bright = (gray > 0.62 * np.percentile(gray, 92)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    big = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.15 * gray.size:
        return None
    page = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(page, cv2.convexHull(big), 1)
    return page


def thread_check(bgr):
    k = SIZE / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    page = _page(gray)
    if page is None:
        return {"state": "ok", "holes": []}
    inside = page > 0
    paper = float(np.median(gray[inside & (gray > np.percentile(gray[inside], 40))]))
    ys, xs = np.nonzero(page)
    band = EDGE_BAND * max(xs.max() - xs.min(), ys.max() - ys.min())
    inner = cv2.erode(page, np.ones((5, 5), np.uint8))
    dist = cv2.distanceTransform(page, cv2.DIST_L2, 5)
    dark = ((gray < 0.5 * paper) & (inner > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))  # thin letters and thread go
    n, ids, stats, cent = cv2.connectedComponentsWithStats(dark, 8)
    bright = inside & (gray > 0.8 * paper)
    if bright.sum() < 200:
        return {"state": "ok", "holes": []}
    paper_lab = np.median(lab[bright], axis=0)
    dev = np.linalg.norm(lab - paper_lab, axis=2) > 22
    coloured = (hsv[..., 1] > 70) & (hsv[..., 2] > 60)
    solid = dev | coloured | (gray < 0.6 * paper)                    # colour or dark pixels
    fine_edges = cv2.dilate(cv2.Canny(gray, 40, 110), np.ones((3, 3), np.uint8)) > 0
    yy, xx = np.mgrid[0:s.shape[0], 0:s.shape[1]]
    holes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        r = np.sqrt(area / np.pi)
        if not HOLE_R[0] <= r <= HOLE_R[1] or not 0.7 <= w / max(h, 1) <= 1.4:
            continue
        cx, cy = cent[i]
        if dist[int(cy), int(cx)] > band:                            # not near a page edge
            continue
        cnt = max(cv2.findContours((ids == i).astype(np.uint8), 0, 2)[0], key=cv2.contourArea)
        if 4 * np.pi * cv2.contourArea(cnt) / max(cv2.arcLength(cnt, True) ** 2, 1) < 0.7:
            continue                                                 # not round
        if any(j != i and stats[j][4] >= 0.3 * area and np.hypot(cent[j][0] - cx, cent[j][1] - cy) < 5 * r
               for j in range(1, n)):
            continue                                                 # letters have neighbours; a hole stands alone
        d = np.hypot(xx - cx, yy - cy)
        ring = (d > 1.5 * r) & (d < 6 * r) & (inner > 0)
        near = (d > 1.5 * r) & (d < 2.2 * r) & (inner > 0)
        if near.sum() < 20 or np.mean(gray[near] > 0.75 * paper) < 0.45:
            continue                                                 # needs paper around the hole
        near_share = (solid & near).sum() / max(near.sum(), 1)
        with_edges = ((solid | fine_edges) & ring).sum() / max(ring.sum(), 1)
        near_edges = ((solid | fine_edges) & near).sum() / max(near.sum(), 1)
        # thread goes THROUGH the hole, so it touches the hole's rim; text and printed dots do not
        if near_share >= NEAR_SHARE or (with_edges >= THREAD_SHARE and near_edges >= 0.10):
            holes.append((int(cx / k), int(cy / k)))
    return {"state": "warn" if holes else "ok", "holes": holes}
