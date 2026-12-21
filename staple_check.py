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