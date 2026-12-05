"""Makes fake 3840x2160 'photos' of an open register for testing.
Run:  python make_test_images.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

rng = np.random.default_rng(7)  # fixed seed = same images every time
WORDS = ["Name", "Rank", "Date", "Joined", "Leave", "Posted", "Pay", "Station", "Remarks",
         "Sharma", "Iyer", "Nair", "Reddy", "Verified", "Transfer", "Promoted", "1987", "1992",
         "Clerk", "Officer", "Entry", "Approved", "Grade", "Service"]


def make_spread(w=2970, h=2100):
    """Draw a flat open book: yellow paper, lines of text, stamp, signature."""
    paper = np.array([185, 215, 235], np.float32)  # yellowish paper (BGR color)
    img = np.empty((h, w, 3), np.float32)
    img[:] = paper
    img += rng.normal(0, 4, (h, w, 1))  # a little paper noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    for page in (0, 1):  # left page, then right page
        x0 = 140 + page * (w // 2)
        for row in range(26):
            y = 190 + row * 70
            cv2.line(img, (x0 - 40, y + 14), (x0 + w // 2 - 260, y + 14), (170, 190, 200), 1)
            txt = " ".join(rng.choice(WORDS, 4))
            cv2.putText(img, txt, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (45, 45, 45), 2, cv2.LINE_AA)
        # red stamp
        c = (x0 + 700, 1750 - page * 200)
        cv2.circle(img, c, 130, (40, 40, 200), 6, cv2.LINE_AA)
        cv2.putText(img, "RECEIVED", (c[0] - 105, c[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (40, 40, 200), 3, cv2.LINE_AA)
        # blue ink signature
        sig = np.array([[x0 + 80 + i * 40, 1800 + int(40 * np.sin(i / 1.5))]
                        for i in range(12)], np.int32)
        cv2.polylines(img, [sig], False, (200, 60, 20), 4, cv2.LINE_AA)
    # dark shadow in the middle (the spine of the book)
    xs = np.arange(w)
    shade = 1 - 0.35 * np.exp(-((xs - w / 2) ** 2) / (2 * 60 ** 2))
    return np.clip(img * shade[None, :, None], 0, 255).astype(np.uint8)


def place(spread, angle, jitter, tilt_light, W=3840, H=2160):
    """Put the book on a dark desk, tilted, with uneven light."""
    sh, sw = spread.shape[:2]
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    base = np.float32([[760, 250], [3080, 250], [3080, 1900], [760, 1900]])
    ctr = base.mean(axis=0)
    R = cv2.getRotationMatrix2D(tuple(ctr), angle, 1.0)           # rotate the book
    dst = (cv2.transform(base[None], R)[0]
           + rng.uniform(-jitter, jitter, (4, 2))).astype(np.float32)  # move corners a bit
    M = cv2.getPerspectiveTransform(src, dst)
    page = cv2.warpPerspective(spread, M, (W, H))
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (W, H))[..., None] > 0
    desk = np.clip(np.full((H, W, 3), (24, 24, 26), np.float32)
                   + rng.normal(0, 3, (H, W, 1)), 0, 255)           # dark desk
    out = np.where(mask, page, desk).astype(np.float32)
    grad = np.linspace(1 - tilt_light, 1 + 0.05, W)[None, :, None]  # light left to right
    return np.clip(out * grad, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "test_images")
    out.mkdir(exist_ok=True)
    # (angle, corner shake, darkness on the left side)
    cfg = [(0, 0, 0.0), (3, 40, 0.15), (-4, 60, 0.25), (6, 80, 0.30), (-2, 30, 0.20), (2, 50, 0.10)]
    for i, (ang, jit, light) in enumerate(cfg, 1):
        cv2.imwrite(str(out / f"spread_{i:02d}.jpg"), place(make_spread(), ang, jit, light),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Wrote {len(cfg)} images to {out}/")