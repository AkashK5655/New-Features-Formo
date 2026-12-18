"""Focus diagnostic for the USB camera. It only reads and moves the lens; it saves two files.

  1. Close Formo (the camera cannot be shared).
  2. Put a page with text under the camera and keep it still.
  3. Run:  python focus_diag.py 1        (1 = the camera number Formo showed, e.g. "camera 1")

Takes about 30 seconds. Then send me focus_diag.jpg and focus_diag.txt.
"""
import sys
import time

import cv2
import numpy as np

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
log = []


def say(msg=""):
    print(msg)
    log.append(msg)


def sharp(frame):
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def grab(cap, n):
    """Read n frames; return the last one."""
    f = None
    for _ in range(n):
        ok, fr = cap.read()
        if ok:
            f = fr
    return f


cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
if not cap.isOpened():
    sys.exit(f"Could not open camera {idx}. Close Formo and any other camera app, then try again.")
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
say(f"Camera {idx} @ {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
grab(cap, 30)

tiles = []


def tile(frame, label):
    h, w = frame.shape[:2]
    c = frame[h // 3: h // 3 + 360, w // 2 - 320: w // 2 + 320].copy()
    c = cv2.resize(c, (480, 270), interpolation=cv2.INTER_AREA)
    cv2.rectangle(c, (0, 0), (480, 30), (255, 255, 255), -1)
    cv2.putText(c, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    tiles.append(c)


# 1. what the camera does by itself
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
say("\n[1] Autofocus ON, waiting 4 s for the camera to focus by itself...")
t_end = time.time() + 4
f = None
while time.time() < t_end:
    f = grab(cap, 1)
f = grab(cap, 5)
af_sharp = sharp(f)
say(f"    reports autofocus={cap.get(cv2.CAP_PROP_AUTOFOCUS)}  focus={cap.get(cv2.CAP_PROP_FOCUS)}  "
    f"sharpness={af_sharp:.0f}")
tile(f, f"AUTOFOCUS ON  s={af_sharp:.0f}")

# 2. switch autofocus off WITHOUT touching the focus value
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
time.sleep(0.6)
f = grab(cap, 8)
say("\n[2] Autofocus switched OFF, focus value not changed:")
say(f"    reports autofocus={cap.get(cv2.CAP_PROP_AUTOFOCUS)}  focus={cap.get(cv2.CAP_PROP_FOCUS)}  "
    f"sharpness={sharp(f):.0f}")
tile(f, f"AF OFF, same  s={sharp(f):.0f}")

# 3. sweep
say("\n[3] Manual sweep (requested -> what the camera reports -> sharpness):")
rows = []
values = list(range(0, 256, 15)) + [255]
for v in values:
    cap.set(cv2.CAP_PROP_FOCUS, float(v))
    time.sleep(0.6)
    grab(cap, 6)
    fr = [grab(cap, 1) for _ in range(3)]
    s = float(np.mean([sharp(x) for x in fr]))
    rb = cap.get(cv2.CAP_PROP_FOCUS)
    rows.append((v, rb, s))
    say(f"    set {v:3d} -> reports {rb:6.1f} -> sharpness {s:8.0f}")
    tile(fr[-1], f"set {v} rep {rb:.0f} s={s:.0f}")
best = max(rows, key=lambda r: r[2])
spread = max(r[2] for r in rows) / max(min(r[2] for r in rows), 1e-6)
say(f"\n    sharpest manual value: {best[0]} (sharpness {best[2]:.0f}); "
    f"best/worst ratio {spread:.2f}; autofocus sharpness was {af_sharp:.0f}")
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
cap.release()

cols = 4
while len(tiles) % cols:
    tiles.append(np.full_like(tiles[0], 255))
sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
cv2.imwrite("focus_diag.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
open("focus_diag.txt", "w", encoding="utf-8").write("\n".join(log))
print("\nSaved focus_diag.jpg and focus_diag.txt - send both to me.")
