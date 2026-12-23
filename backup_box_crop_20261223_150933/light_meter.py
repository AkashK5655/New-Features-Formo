"""Live lighting check for FORMO Scanner (no Qt needed).

light_check(bgr, corners) looks at the page area of a live preview frame and says
whether the light is good, too dark, too bright (paper burnt out) or uneven
(one side darker). It works on any page, not only a blank sheet, because it
compares the PAPER level (bright pixels) in the four quarters of the page, and
ignores the ink. Runs on a tiny copy of the picture, so it costs almost nothing.
"""
import cv2
import numpy as np

W, H = 160, 90          # size of the small copy that is measured

DARK_BELOW = 140        # paper level under this: too dark
BRIGHT_MEDIAN = 250     # median pixel this high and paper >= BRIGHT_PAPER: burnt out
BRIGHT_PAPER = 253
UNEVEN_WARN = 0.92      # darkest quarter / brightest quarter under this: a little uneven
UNEVEN_BAD = 0.82       # under this: clearly uneven


def _page_mask(corners):
    mask = np.zeros((H, W), np.uint8)
    if corners is not None:
        pts = (np.asarray(corners, dtype=np.float32) * np.array([W, H])).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=2)   # skip the ragged edge
    else:
        mask[int(H * .1):int(H * .9), int(W * .1):int(W * .9)] = 255      # central 80%
    return mask


GRID_X, GRID_Y = 6, 5


def _uneven(gray, xs, ys):
    """Compare the paper level of small cells across the page.
    Returns (ratio, where): ratio = darkest area / brightest area (1.0 = even),
    where = e.g. "top right corner" or "right side"."""
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    inside = np.zeros(gray.shape, bool)
    inside[ys, xs] = True
    cells = np.full((GRID_Y, GRID_X), np.nan, np.float32)
    for j in range(GRID_Y):
        for i in range(GRID_X):
            ax, bx = x0 + (x1 - x0) * i // GRID_X, x0 + (x1 - x0) * (i + 1) // GRID_X
            ay, by = y0 + (y1 - y0) * j // GRID_Y, y0 + (y1 - y0) * (j + 1) // GRID_Y
            m = inside[ay:by, ax:bx]
            if m.sum() >= 0.5 * max(1, m.size) and m.sum() >= 40:
                cells[j, i] = np.percentile(gray[ay:by, ax:bx][m], 90)   # the paper, not the ink
    valid = cells[~np.isnan(cells)]
    if valid.size < 12:
        return 1.0, ""
    ref = float(np.median(np.sort(valid)[-max(3, valid.size // 3):]))    # the brightest third
    cells[cells < 0.55 * ref] = np.nan      # far too dark for shaded paper: a photo or heavy print
    areas = {
        "left side": cells[:, :2], "right side": cells[:, -2:],
        "top edge": cells[:2, :], "bottom edge": cells[-2:, :],
        "top left corner": cells[:2, :2], "top right corner": cells[:2, -2:],
        "bottom left corner": cells[-2:, :2], "bottom right corner": cells[-2:, -2:],
    }
    worst, name = 1.0, ""
    for label, block in areas.items():
        v = block[~np.isnan(block)]
        if v.size < 2:
            continue
        r = float(np.median(v)) / max(ref, 1.0) if "corner" not in label else float(np.mean(v)) / max(ref, 1.0)
        if r < worst:
            worst, name = r, label
    return worst, name


def light_check(bgr, corners=None):
    """Return a dict: state ('ok'|'warn'|'bad'|'none'), text, score (0-100),
    paper, median, ratio. state 'none' means there was nothing to measure."""
    none = {"state": "none", "text": "Light: -", "score": 0,
            "paper": 0.0, "median": 0.0, "ratio": 1.0}
    if bgr is None or bgr.size == 0:
        return none
    small = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(_page_mask(corners))
    if len(xs) < 400:
        return none
    vals = gray[ys, xs].astype(np.float32)
    median = float(np.median(vals))
    paper = float(np.percentile(vals, 90))

    ratio, where = _uneven(gray, xs, ys)

    if paper < DARK_BELOW:
        return {"state": "bad", "text": "Light: too dark - add light",
                "score": int(max(0, min(100, paper / DARK_BELOW * 60))),
                "paper": paper, "median": median, "ratio": ratio}
    if median >= BRIGHT_MEDIAN and paper >= BRIGHT_PAPER:
        return {"state": "bad", "text": "Light: too bright - lower the lamp or move it away",
                "score": 40, "paper": paper, "median": median, "ratio": ratio}
    if ratio < UNEVEN_BAD:
        return {"state": "bad", "text": f"Light: uneven - {where} is much darker",
                "score": int(max(0, ratio * 100)), "paper": paper, "median": median, "ratio": ratio}
    if ratio < UNEVEN_WARN:
        return {"state": "warn", "text": f"Light: a little uneven - {where} is darker",
                "score": int(ratio * 100), "paper": paper, "median": median, "ratio": ratio}
    return {"state": "ok", "text": "Light: good", "score": 100,
            "paper": paper, "median": median, "ratio": ratio}