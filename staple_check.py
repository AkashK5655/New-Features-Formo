"""
staple_check.py - problem 3: printed A4 sheets are stapled into the register.

The staple is a small, thin, very dark (or shiny) bar, lying alone in the margin of the
paper. Handwriting is made of curves and sits in crowds; ruled lines are very long.
So we look for: short + thin + straight + solid + alone.

staple_check(bgr) -> None if it cannot judge, else {"state": "ok"|"warn", "count": n}
Classic image processing, no AI.
"""
import cv2
import numpy as np

import fold_check

WORK_W = 1280
KERNEL = 11               # thin features narrower than this (pixels at 1280 wide) are kept
DARK_MIN = 60             # how much darker than its surroundings a staple must be
SHINY_MIN = 90            # ...or how much brighter (shiny metal)
LEN_MIN, LEN_MAX = 0.012, 0.045      # staple length, as a share of the picture width
THICK_MAX = 0.008                    # staple thickness, as a share of the picture width
ASPECT_MIN = 3.5
FILL_MIN = 0.5
ALONE_MAX = 0.02          # share of dark pixels allowed round it (text nearby = not a staple)


def staple_check(bgr):
    h, w = bgr.shape[:2]
    s = WORK_W / float(w)
    img = cv2.resize(bgr, (WORK_W, int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
    H, W = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    paper = fold_check._paper_mask(img)
    paper = cv2.resize(paper, (W, H), interpolation=cv2.INTER_NEAREST)
    if (paper > 0).mean() < 0.15:
        return None
    er = max(3, int(W * 0.012))
    paper = cv2.erode(paper, np.ones((er, er), np.uint8)) > 0       # keep away from the page edge

    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL, KERNEL))
    dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se)
    shiny = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se)
    cand = (((dark > DARK_MIN) | (shiny > SHINY_MIN)) & paper).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    ink = (dark > 40)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand, 8)
    count = 0
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 12:
            continue
        pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(pts)
        L, T = max(rw, rh), max(1.0, min(rw, rh))
        if not (LEN_MIN * W <= L <= LEN_MAX * W) or T > THICK_MAX * W or L / T < ASPECT_MIN:
            continue
        if area / (L * T) < FILL_MIN:
            continue
        r = int(2.2 * L)                                            # is it alone?
        x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r)
        y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r)
        zone = ink[y0:y1, x0:x1] & (lab[y0:y1, x0:x1] != i)
        if zone.mean() <= ALONE_MAX:
            count += 1
    return {"state": "warn" if count else "ok", "count": count}
