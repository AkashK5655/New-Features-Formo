"""Centre paper check: a gummed paper hanging over the centre of an open register.

Looks near the centre for a long upright paper edge that starts or stops inside the page.
The fold and the ruled columns run almost the whole page height, so they are ignored."""
import cv2
import numpy as np

W, H = 960, 640


def _page(bgr, corners):
    """The open register only, resized to 960 x 640."""
    h, w = bgr.shape[:2]
    if corners is not None:
        pts = (np.asarray(corners, np.float32) * np.array([w, h], np.float32)).astype(np.float32)
    else:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = cv2.convexHull(max(cnts, key=cv2.contourArea))
        if cv2.contourArea(c) < 0.2 * w * h:
            return None
        quad = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(quad) != 4:
            quad = cv2.boxPoints(cv2.minAreaRect(c))
        s, d = quad.sum(1), quad[:, 0] - quad[:, 1]
        pts = np.float32([quad[s.argmin()], quad[d.argmax()], quad[s.argmax()], quad[d.argmin()]])
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    return cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(pts, dst), (W, H))


def centre_paper_check(bgr, corners=None):
    page = _page(bgr, corners)
    if page is None:
        return {"state": "ok", "edges": []}
    g = cv2.GaussianBlur(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edge = (np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) > 30).astype(np.uint8)
    edge = cv2.dilate(edge, np.ones((1, 3), np.uint8))                      # allow a slight tilt
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    edge = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((45, 1), np.uint8))   # drops writing
    n, _, stats, _ = cv2.connectedComponentsWithStats(edge, 8)
    found = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        middle = 0.28 * W <= x + bw / 2 <= 0.72 * W
        inside = y > 0.04 * H or y + bh < 0.96 * H
        if middle and inside and 0.18 * H <= bh <= 0.85 * H:
            found.append((int(x), int(y), int(bw), int(bh)))
    return {"state": "warn" if found else "ok", "edges": found}


# ---- added below: ignore printed boxes (old code above is not changed) ----
_old_centre_paper_check = centre_paper_check


def _lines_continue(lines, x, y, bw, bh):
    """True when the ruled lines go straight across this upright edge (printed box, not paper)."""
    mid = x + bw // 2
    left = lines[y:y + bh, max(mid - 40, 0):max(mid - 6, 0)].mean(axis=1) > 0.6 * 255
    right = lines[y:y + bh, mid + 6:mid + 40].mean(axis=1) > 0.6 * 255
    right = np.convolve(right, np.ones(7), "same") > 0          # allow a little slope
    return left.sum() >= 6 and (left & right).sum() >= 0.5 * left.sum()


def centre_paper_check(bgr, corners=None):
    old = _old_centre_paper_check(bgr, corners)
    if old["state"] != "warn":
        return old
    g = cv2.cvtColor(_page(bgr, corners), cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 17), np.uint8))   # long flat lines only
    edges = [e for e in old["edges"] if not _lines_continue(lines, *e)]
    return {"state": "warn" if edges else "ok", "edges": edges}


# ---- ADDED: is the paper really over the centre? (old code above is not changed) ----
def paper_crosses_centre(bgr, corners=None):
    """The gap between the two pages has no writing or ruled lines. A paper over it adds some."""
    page = _page(bgr, corners)
    if page is None:
        return True
    g = cv2.GaussianBlur(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    strip = g[int(0.07 * H):int(0.94 * H), int(0.493 * W):int(0.507 * W)]
    flat_edge = np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1)) > 30
    return bool(np.any(flat_edge.mean(axis=1) > 0.6))