"""Fold check: a long SLANTED line where bright paper meets a dark area.
Page edges and printed headers run level or upright; a folded corner runs diagonally."""
import cv2
import numpy as np


def _angle_off(a, base):
    d = (a - base) % 90
    return min(d, 90 - d)


def _standing_page(g, paper):
    """A tall mid-grey strip (a page standing up or turning) right beside the white paper."""
    h, w = g.shape
    table = np.percentile(g, 10)
    near = cv2.dilate((g > paper * 0.65).astype(np.uint8), np.ones((15, 15), np.uint8))
    for margin in (10, 16):
        mid = ((g > table + margin) & (g < paper * 0.55)).astype(np.uint8)
        mid = cv2.morphologyEx(mid, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        mid = cv2.morphologyEx(mid, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mid, 8)
        for i in range(1, n):
            x, _, bw, _, _ = stats[i]
            if x <= 3 or x + bw >= w - 3 or not 0.08 * w <= bw <= 0.40 * w:
                continue                                  # touches the side: that is the table
            if ((lab == i) & (near > 0)).any(axis=1).mean() > 0.9:
                return True
    return False


def _flap_edge(g, paper):
    """A long slanted edge between the black table and a grey-blue turned-over flap."""
    table = np.percentile(g, 10)
    k = np.ones((11, 11), np.uint8)
    black = (g < table + 12).astype(np.uint8)
    flap = ((g > table + 20) & (g < paper * 0.75)).astype(np.uint8)
    flap = cv2.morphologyEx(flap, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    near = cv2.dilate((g > paper * 0.75).astype(np.uint8), np.ones((221, 221), np.uint8))
    edge = cv2.Canny(g, 15, 45) & ((cv2.dilate(black, k) & cv2.dilate(flap, k) & near) * 255)
    found = cv2.HoughLinesP(edge, 1, np.pi / 180, 45, minLineLength=100, maxLineGap=10)
    for x1, y1, x2, y2 in (found.reshape(-1, 4) if found is not None else []):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 90
        if min(a, 90 - a) > 22:
            return True
    return False


def _black_patch(g):
    """For a picture that is mostly page (paper reaches the left side): a saved page should
    have no large black area. Black headers are low strips, so they are ignored."""
    h, w = g.shape
    if np.median(g[:, :max(4, w // 50)]) < np.percentile(g, 75) * 0.6:
        return False                                      # table on the left: a camera view
    black = cv2.morphologyEx((g < 55).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(black, 8)
    return any(st[3] > 0.16 * h and st[4] > 0.035 * h * w for st in stats[1:])


def fold_check(bgr):
    s = cv2.resize(bgr, (640, int(bgr.shape[0] * 640 / bgr.shape[1])), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    paper = np.percentile(g, 75)
    if _black_patch(g):
        return {"state": "warn", "where": "page covered or folded"}
    if _flap_edge(g, paper):
        return {"state": "warn", "where": "turned-over page"}
    if _standing_page(g, paper):
        return {"state": "warn", "where": "page standing up"}
    k = np.ones((9, 9), np.uint8)
    dark = cv2.morphologyEx((g < paper * 0.55).astype(np.uint8), cv2.MORPH_OPEN, k)
    light = (g > paper * 0.65).astype(np.uint8)
    edge = cv2.Canny(g, 40, 120) & ((cv2.dilate(dark, k) & cv2.dilate(light, k)) * 255)
    found = cv2.HoughLinesP(edge, 1, np.pi / 180, 40, minLineLength=60, maxLineGap=8)
    if found is None:
        return {"state": "ok", "where": ""}
    lines = [(np.hypot(x2 - x1, y2 - y1), np.degrees(np.arctan2(y2 - y1, x2 - x1)), x1, y1, x2, y2)
             for x1, y1, x2, y2 in found.reshape(-1, 4)]
    # how the page itself is turned: the angle most of the straight length agrees on
    base = max(range(-45, 45), key=lambda t: sum(l[0] for l in lines if _angle_off(l[1], t) < 4))
    if abs(base) > 30:
        base = 0
    slant = [l for l in lines if _angle_off(l[1], base) > 18]
    if not slant:
        return {"state": "ok", "where": ""}
    _, _, x1, y1, x2, y2 = max(slant)
    where = ("top " if y1 + y2 < g.shape[0] else "bottom ") + ("left" if x1 + x2 < 640 else "right")
    return {"state": "warn", "where": where + " corner"}