"""Thread check: warns only when a long, curved, thin thread is seen on the page.
A punched hole on its own should not warn."""
import cv2
import numpy as np


def _remove_ruled_lines(bgr):
    """Paint out long flat and upright lines, so they are not taken for thread."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    size = max(25, bgr.shape[1] // 25)
    flat = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, size), np.uint8))
    upright = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((size, 1), np.uint8))
    lines = cv2.dilate(flat | upright, np.ones((3, 3), np.uint8))
    return cv2.inpaint(bgr, lines, 3, cv2.INPAINT_TELEA)


def _curved_threads(bgr):
    k = 960.0 / bgr.shape[1]
    clean = _remove_ruled_lines(bgr)
    s = cv2.resize(clean, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[..., 1]

    # find the page, and stay a little inside it (not the book cover)
    _, bright = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    page = np.zeros_like(g)
    cv2.drawContours(page, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    page = cv2.erode(page, np.ones((11, 11), np.uint8))

    # dark or strongly coloured marks on the page
    mask = (((g < 115) | (sat > 110)) & (page > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # cut out thick spots (punched holes, blots) so they do not hide a joined thread
    thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    mask[cv2.dilate(thick, np.ones((3, 3), np.uint8)) > 0] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    found = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < 60 or h < 60 or area < 200 or area > 0.2 * w * h:    # long, both ways, thin
            continue
        blob = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        if cv2.distanceTransform(np.pad(blob, 1), cv2.DIST_L2, 3).max() > 9:
            continue                                                 # too thick
        pts = np.column_stack(np.nonzero(blob)[::-1]).astype(np.float32)
        box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
        near = np.mean([abs(cv2.pointPolygonTest(box, (float(px), float(py)), True)) < 5
                        for px, py in pts[::4]])
        full = cv2.contourArea(cv2.convexHull(pts)) / max(cv2.contourArea(box), 1.0)
        if near > 0.7 or full > 0.85:                                # outline of a paper or box
            continue
        found.append((int(x / k), int(y / k), int(w / k), int(h / k)))
    return found


def thread_check(bgr, *args):
    h, w = bgr.shape[:2]
    middle = bgr[h // 4:3 * h // 4, w // 4:3 * w // 4]
    if np.median(cv2.cvtColor(middle, cv2.COLOR_BGR2HSV)[..., 1]) > 80:
        return {"state": "ok", "holes": [], "threads": []}          # strongly coloured page
    threads = _curved_threads(bgr)
    if threads:
        print("thread seen at:", threads)
    return {"state": "warn" if threads else "ok", "holes": [], "threads": threads}