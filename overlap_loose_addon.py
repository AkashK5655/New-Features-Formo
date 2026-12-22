"""Detects small or A4 loose papers lying on a register page."""
import cv2
import numpy as np


def _has_shadow(gray, box):
    """True when a side has a thin strip darker than BOTH the paper outside and inside it."""
    h, w = gray.shape
    centre = box.mean(axis=0)
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        d = (b - a) / max(float(np.linalg.norm(b - a)), 1.0)
        n = np.array([-d[1], d[0]])
        if np.dot((a + b) / 2 - centre, n) < 0:
            n = -n                                           # point away from the rectangle
        hits, total = 0, 0
        for t in np.linspace(0.15, 0.85, 20):
            c = a + (b - a) * t
            pts = [c + n * o for o in (2, 4, 6, 8, 10, 22, 26, -8, -11, -14)]
            if any(not (0 <= p[0] < w and 0 <= p[1] < h) for p in pts):
                continue
            v = [float(gray[int(p[1]), int(p[0])]) for p in pts]
            dark = min(v[:5])
            total += 1
            # a flat darker patch is as dark inside as at its border, so it fails the second test
            hits += dark < min(v[5:7]) - 4 and dark < float(np.median(v[7:])) - 4
        if total >= 10 and hits / total >= 0.85:
            return True
    return False


def _loose_sheets(bgr):
    """Plain rectangles with their own boundary and shadow."""
    k = 960.0 / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    # blue channel: separates cream paper from the page better than grey does
    clean = cv2.morphologyEx(s[:, :, 0], cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    clean = cv2.GaussianBlur(clean, (3, 3), 0)
    _, bright = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    page = max(cnts, key=cv2.contourArea)
    page_area = cv2.contourArea(page)
    if page_area < 0.2 * gray.size:
        return []
    edges = cv2.dilate(cv2.Canny(clean, 10, 30), np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((edges == 0).astype(np.uint8), 4)
    thin = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(np.float32)
    found = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches = x <= 1 or y <= 1 or x + w >= gray.shape[1] - 1 or y + h >= gray.shape[0] - 1
        if touches or not 0.008 * page_area <= area <= 0.4 * page_area:
            continue
        part = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        c = max(cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        c = c + np.array([x, y])
        rect = cv2.minAreaRect(c)
        (_, _), (a, b), _ = rect
        if min(a, b) < 45 or max(a, b) / min(a, b) > 4 or cv2.contourArea(c) / (a * b) < 0.85:
            continue
        if cv2.pointPolygonTest(page, (float(x + w / 2), float(y + h / 2)), False) < 0:
            continue
        if _has_shadow(thin, cv2.boxPoints(rect)):
            found.append((int(x / k), int(y / k)))
    return found


def overlap_check(bgr, base_check=None):
    """Loose-sheet search. Pass your original check as base_check to keep its marks too."""
    marks = list(base_check(bgr)["edges"]) if base_check else []
    marks += _loose_sheets(bgr)
    return {"state": "warn" if marks else "ok", "edges": marks}


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        image = cv2.imread(path)
        print(path, overlap_check(image) if image is not None else "could not read image")