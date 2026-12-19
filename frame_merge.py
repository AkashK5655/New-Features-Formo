"""Frame averaging for FORMO Scanner (separate file, nothing else in the project changes).

Idea: the page is still, so several frames show the same page. Averaging them keeps the
page and cancels random camera noise and JPEG speckle. It only mixes real pixels of the
same page, so it cannot change a digit.

Safety rules (a frame is used only if it passes ALL of them):
  1. It is compared with the sharpest frame (the reference).
  2. Its position must match the reference to within MAX_SHIFT_PX full-size pixels
     (phase correlation on the area with the most writing; skipped if not reliable). Frames are never shifted or resampled,
     so the averaging cannot blur the writing by itself.
  3. Its brightness pattern must match: mean difference below MAX_DIFF grey levels
     (rejects a hand, a turning page, or a light change).
If fewer than 2 frames pass, the sharpest single frame is returned unchanged.
"""
import cv2
import numpy as np

MAX_FRAMES = 8          # never average more than this many frames
MAX_SHIFT_PX = 0.30     # largest allowed shift (full-size pixels) between frames
MAX_DIFF = 3.0          # largest allowed mean grey difference (0-255) between frames
CROP = 1024             # size of the square (most writing) used for the position check
MIN_RESPONSE = 0.10     # how sure the position check must be; below this the frame is skipped


def _sharpness(img):
    h, w = img.shape[:2]
    c = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def _textured_box(ref, size=CROP):
    """Top-left corner (x, y) of the square with the most writing, found on a small copy."""
    g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY) if ref.ndim == 3 else ref
    h, w = g.shape
    s = 480.0 / max(h, w)
    small = cv2.resize(g, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1)
    energy = cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), 2)
    k = max(8, int(min(size, h, w) * s))
    box = cv2.boxFilter(energy, -1, (k, k), normalize=True)
    cy, cx = np.unravel_index(int(np.argmax(box)), box.shape)
    side = min(size, h, w)
    x0 = int(np.clip(cx / s - side / 2, 0, w - side))
    y0 = int(np.clip(cy / s - side / 2, 0, h - side))
    return x0, y0, side


def _crop_gray(img, box):
    x0, y0, side = box
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return np.ascontiguousarray(g[y0:y0 + side, x0:x0 + side]).astype(np.float32)


def _small_gray(img, long_side=480):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = long_side / max(g.shape)
    return cv2.resize(g, (max(1, int(g.shape[1] * s)), max(1, int(g.shape[0] * s))),
                      interpolation=cv2.INTER_AREA)


def merge_frames(frames, max_frames=MAX_FRAMES):
    """Return (picture, number_of_frames_used). Falls back to the sharpest single frame."""
    uniq, seen = [], set()
    for f in frames:                       # drop None and the same picture listed twice
        if f is not None and id(f) not in seen:
            seen.add(id(f))
            uniq.append(f)
    if not uniq:
        return None, 0
    ref = max(uniq, key=_sharpness)
    if len(uniq) < 2:
        return ref, 1

    box = _textured_box(ref)
    ref_c = _crop_gray(ref, box)
    window = cv2.createHanningWindow((ref_c.shape[1], ref_c.shape[0]), cv2.CV_32F)
    ref_s = _small_gray(ref).astype(np.float32)

    good = [ref]
    for f in uniq:
        if f is ref or len(good) >= max_frames:
            continue
        if f.shape != ref.shape:
            continue
        diff = float(np.mean(np.abs(_small_gray(f).astype(np.float32) - ref_s)))
        if diff > MAX_DIFF:                # something moved or the light changed
            continue
        (dx, dy), response = cv2.phaseCorrelate(ref_c, _crop_gray(f, box), window)
        if response < MIN_RESPONSE:        # the position check is not reliable: do not risk it
            continue
        if abs(dx) > MAX_SHIFT_PX or abs(dy) > MAX_SHIFT_PX:
            continue
        good.append(f)

    if len(good) < 2:
        return ref, 1
    acc = np.zeros(ref.shape, np.float32)
    for f in good:
        acc += f
    return np.clip(np.rint(acc / len(good)), 0, 255).astype(np.uint8), len(good)
