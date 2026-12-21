"""Finger check: a skin-coloured shape coming in from the picture edge, next to print."""
import cv2
import numpy as np


def finger_check(bgr):
    k = 640.0 / bgr.shape[1]
    s = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    ycc = cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycc, (50, 140, 80), (235, 175, 125))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    gray = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    paper = (gray > 140).astype(np.uint8)
    inner = cv2.erode(cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)),
                      np.ones((7, 7), np.uint8))
    edges = cv2.Canny(gray, 60, 150)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(skin, 8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        from_outside = x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3
        if not from_outside or not 500 <= area <= 0.15 * w * h:
            continue
        blob = (lab == i).astype(np.uint8)
        ring = (cv2.dilate(blob, np.ones((41, 41), np.uint8)) > 0) & (blob == 0) & (inner > 0)
        if ring.sum() > 200 and (edges[ring] > 0).mean() > 0.04:      # print beside the finger
            return {"state": "warn"}
    return {"state": "ok"}
