# Handoff Overview: Overhead A3 Book Scanner

## 1. Purpose

This is a Python desktop prototype for digitizing open registers/books placed
on a dark desk beneath an overhead or A3-style USB camera.

- **Target users:** people who need to capture a two-page spread and turn it
  into page images and a PDF.
- **Scanner type:** overhead document/book scanner. It is not a barcode,
  QR-code, or network/port scanner.
- **Primary input:** live UVC webcam frames or image files from a test folder.
- **Output:** sequential JPEG page files and a multi-page PDF for each session.

The prototype can find the bright book shape, perspective-straighten it,
optionally split it down the middle, clean it in three modes, save page
images, undo the latest capture, and export all page images as a PDF.

## 2. Tech stack

- **Language:** Python 3
- **README minimum:** Python 3.9+
- **Observed interpreter:** a system Python 3.15.2 was present during this
  handoff, but no dependencies were installed for it.
- **GUI/window system:** OpenCV highgui (`cv2.namedWindow`, `imshow`,
  trackbars, mouse callbacks)
- **Vision/math:** OpenCV (`opencv-python>=4.5`) and NumPy (`numpy>=1.21`)
- **Image handling:** Pillow (`Pillow>=9.0`) and OpenCV
- **PDF assembly:** `img2pdf>=0.4.4`
- **Platform:** Windows-oriented live capture uses OpenCV DirectShow
  (`cv2.CAP_DSHOW`); the code falls back to `cv2.CAP_ANY` on non-Windows
  platforms.
- **External APIs/services:** none. There is no network API, database, cloud
  service, authentication, or secret configuration.
- **Environment variables:** none are used.

Exact resolved versions were not available because the ignored `.venv` shown
by the repository design was no longer present at handoff time.

## 3. Project structure

```text
D:\book_scanner\
|-- .gitignore                 Excludes scans/, __pycache__/, and .venv/
|-- README.md                  User-facing setup, controls, workflow, and limitations
|-- HANDOFF.md                 This continuation guide
|-- requirements.txt           Python dependency lower bounds
|-- main.py                    CLI, app/window loop, controls, batch mode, capture flow
|-- camera.py                  Live UVC webcam source and fake folder-image source
|-- processor.py               Book detection, perspective warp, split, and image cleanup
|-- session.py                 Dated session directories, JPEG saving, counts, and undo
|-- pdf_exporter.py            Converts a session's JPEG pages into one PDF
|-- make_test_images.py        Generates deterministic 3840x2160 synthetic test images
|-- test_images\               Six synthetic 3840x2160 spread photos
|-- sample_output\             Example PDFs and captured page images
|-- scans\                     Generated session directories
|-- __pycache__\               Local Python bytecode cache
|-- .git\                      Git repository metadata
```

### Important files

| File | Responsibility |
|---|---|
| `main.py` | Owns the interactive OpenCV window and the command-line interface. |
| `camera.py` | Chooses and reads live cameras or ordered images from a folder. |
| `processor.py` | Implements all image-processing stages and the combined pipeline. |
| `session.py` | Creates session folders and manages capture/page filenames and undo. |
| `pdf_exporter.py` | Finds `Page_*.jpg` files in a session and converts them to PDF. |
| `make_test_images.py` | Creates synthetic book images with rotation, jitter, and lighting variation. |

## 4. How it works

### Interactive live/folder flow

1. `main.py` parses `--camera`, `--folder`, `--out`, `--batch`, `--single`, and
   `--mode`.
2. It creates either a live `Camera` or a `FolderSource`.
3. `App` creates a new `Session` directory under the selected output root.
4. The main loop reads a frame repeatedly.
5. The frame is resized only for preview display. Corner coordinates remain
   normalized from 0 to 1 so they work for preview and full-resolution frames.
6. `processor.detect_page()` downsamples the preview to at most 640 pixels on
   its longest side, converts it to grayscale, Otsu-thresholds it, cleans the
   mask, finds contours, and returns four ordered corners.
7. The preview draws a green automatic box or yellow manual dots. It also
   draws the optional cyan split line.
8. On `Space`, `App.capture()` reads the latest full-size frame and calls
   `processor.process_capture(...)`.
9. The processor:
   - perspective-warps the frame using the normalized corners, or keeps the
     full frame if corners are unavailable;
   - splits the flattened spread at the midpoint plus the split-offset value,
     or leaves it whole;
   - applies original, enhanced-color, or enhanced-B&W processing.
10. `Session.save()` names and saves the resulting JPEG(s) at quality 95.
11. `Z` deletes the files for the most recent capture via `Session.undo()`.
12. `P` calls `pdf_exporter.export_pdf()` to create
    `<session-folder>/<session-folder-name>.pdf`.

### Batch flow

`python main.py --folder test_images --batch` creates a folder source and session,
processes every image once, detects corners automatically, saves the selected
pages, and immediately exports a PDF. It does not open an OpenCV window.

## 5. How to run it

### Setup

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The README also permits a global install:

```powershell
pip install -r requirements.txt
```

No environment variables or configuration files are required.

### Commands

```powershell
python make_test_images.py
python main.py --folder test_images
python main.py --list
python main.py --camera 0
python main.py --folder test_images --batch
python main.py --folder test_images --batch --single --mode original
```

Batch `--mode` choices are `original`, `enhanced`, and `bw`.

### Interactive keyboard controls

| Key | Action |
|---|---|
| Space | Capture/process/save |
| Z | Undo latest capture |
| S | Toggle dual-page split |
| M | Cycle original/enhanced/B&W |
| P | Export PDF |
| A | Toggle autofocus for live camera |
| E / Shift+E | Decrease/increase exposure |
| C | Enter manual four-corner dragging |
| R | Return to automatic corner detection |
| N | Advance the test folder |
| Q / Esc | Quit |

The **Split offset** trackbar moves the split line. The **Focus** trackbar is
available only for live cameras.

## 6. Current status

### Working/implemented

- Interactive live-camera and folder-image modes
- Camera enumeration
- DirectShow live camera capture with requested 3840x2160 MJPG
- Background thread for continuously refreshing live frames
- Preview downscaling
- Automatic contour/corner detection
- Manual corner dragging
- Perspective flattening
- Optional two-page split
- Adjustable split offset
- Original, enhanced-color, and adaptive-threshold B&W modes
- Dated session folders with collision suffixes
- Sequential page saving at JPEG quality 95
- Undo of the latest capture
- PDF export through `img2pdf`
- Synthetic test image generation
- Batch processing
- Basic status/error messages in the OpenCV window

### Tested according to repository documentation

- Synthetic 3840x2160 photos in test mode: tilted book, uneven light
- A laptop camera in live mode at 1280x720
- Camera resolution mismatch warning

### Half-finished/uncertain

- Real 4K USB webcam behavior is not tested
- Autofocus, manual focus, and exposure controls are driver-dependent and not
  verified on target hardware
- Folder/batch behavior is not a replacement for an end-to-end live test
- No automated test suite
- No formal packaging or entry-point installer

### Known bugs/errors/limitations

- The project has no automated tests.
- The B&W mode can lose very faint pencil text.
- Saving occurs on the main thread and is estimated to take about 0.2 seconds
  per capture.
- The focus/exposure APIs depend heavily on camera driver support; values vary
  and no universal correct exposure is known.
- The page curvature near the spine is not corrected. The app only performs a
  planar perspective transform.
- Detection assumes the open book is a large, bright shape on a darker desk.
  A bright desk, textured desk, or overlapping objects may confuse detection.
- `Camera.read()` may return `None` until the capture thread has read its first
  frame.
- Test-folder navigation wraps to the first image.
- Batch corner detection is applied independently to each full-resolution image.
- There is no explicit handling for camera-API read failures beyond
  warning/saving the full frame in capture mode.
- At handoff time, the dependencies and virtual environment were not present
  in the activated machine environment, so a batch smoke test could not run.

## 7. Pending work

No TODO markers or formal issue list are present. The clearest next work items
come from documented limitations and missing coverage:

- Add dependencies back to a real `.venv` and verify setup on the target OS.
- Test with the intended real 4K overhead webcam.
- Calibrate camera-specific MJPG, autofocus, focus, and exposure behavior.
- Tune book detection for actual desk/page/background conditions.
- Improve spine curvature correction, if required.
- Test and tune adaptive B&W processing for faint pencil text.
- Add a focused automated test suite:
  - synthetic detection;
  - four-corner ordering;
  - split offset boundaries;
  - each processing mode;
  - session naming and undo;
  - PDF page ordering;
  - batch behavior.
- Consider moving capture/save/export work off the GUI thread if performance
  matters.
- Improve camera and export error recovery in the UI.
- Consider PDF ordering and split-mode changes for existing session files.

## 8. Important decisions and constraints

- OpenCV is used directly for both preview UI and image processing. Keep the
  current `cv2` import patterns unless intentionally replacing the UI.
- Camera coordinates and manual/automatic corner coordinates are normalized
  floats stored in **top-left, top-right, bottom-right, bottom-left** order.
- Preview and capture dimensions share normalized corners. Do not replace them
  with preview-pixel coordinates without converting to full-image coordinates.
- Live capture is intentionally requested as MJPG at 3840x2160, but the
  implementation accepts whatever resolution the camera driver delivers.
- The live frame is continuously refreshed in a daemon thread. `read()` returns
  the newest available frame, not a blocking frame acquisition.
- In enhanced mode, contrast is changed on LAB `L` only so color ink/stamps
  remain present.
- JPEG page quality is fixed at 95.
- PDF export uses `img2pdf` fixed 300-DPI layout, preserving JPEG encoding
  rather than re-encoding image pixels.
- Session directories are created with minute resolution
  `session_YYYYMMDD_HHMM`; collisions receive `_2`, `_3`, and so on.
- Captures are numbered by the capture count, not by existing files, while a
  session object is alive.
- `undo()` removes only pages recorded by the current session object; it does
  not scan and delete orphaned files.
- `Page_*.jpg` sorting determines PDF order. Preserve filenames and naming
  conventions.
- Avoid committing `scans/`, test outputs, virtual environments, or
  `__pycache__`; they are ignored in `.gitignore`.

## 9. Key code

The most important implementation files are `main.py`, `processor.py`, and
`camera.py`. The complete code for those files and `requirements.txt` follows.

### `requirements.txt`

```text
opencv-python>=4.5
numpy>=1.21
Pillow>=9.0
img2pdf>=0.4.4
```

### `main.py`

```python
"""Overhead book scanner - main program with the window and keyboard controls.

  python main.py                       # live camera
  python main.py --list                # show camera numbers
  python main.py --camera 1            # pick a camera
  python main.py --folder test_images  # test mode, no camera needed
  python main.py --folder test_images --batch   # no window: process all + make PDF
"""
import argparse
import sys
import time

import cv2
import numpy as np

import processor as proc
from camera import Camera, FolderSource, list_cameras
from pdf_exporter import export_pdf
from session import Session

WIN = "Book Scanner"
PREVIEW_W, PREVIEW_H = 1280, 720
GREEN, YELLOW, CYAN, RED = (0, 255, 0), (0, 200, 255), (255, 255, 0), (0, 0, 255)


class App:
    def __init__(self, source, out_root):
        self.src = source
        self.session = Session(out_root)
        self.split = True
        self.mode = proc.ENHANCED
        self.corners = None
        self.manual = False
        self.drag = None
        self.pv_size = (PREVIEW_W, PREVIEW_H)
        self.autofocus = True
        self.exposure = source.get_exposure()
        self.status = "Ready - press SPACE to capture"
        self.status_until = 0

    def say(self, msg, secs=4):
        self.status, self.status_until = msg, time.time() + secs
        print(msg)

    def offset_frac(self):
        return (cv2.getTrackbarPos("Split offset", WIN) - 50) / 1000.0

    def make_preview(self, frame):
        h, w = frame.shape[:2]
        s = min(PREVIEW_W / w, PREVIEW_H / h, 1.0)
        pv = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
        self.pv_size = (pv.shape[1], pv.shape[0])
        return pv

    def update_auto(self, pv):
        c = proc.detect_page(pv)
        if c is None:
            return
        if self.corners is not None and np.abs(self.corners - c).max() < 0.1:
            self.corners = 0.6 * self.corners + 0.4 * c
        else:
            self.corners = c

    def on_mouse(self, event, x, y, flags, _):
        if not self.manual or self.corners is None:
            return
        pw, ph = self.pv_size
        pts = self.corners * np.array([pw, ph])
        if event == cv2.EVENT_LBUTTONDOWN:
            d = np.linalg.norm(pts - np.array([x, y]), axis=1)
            if d.min() < 30:
                self.drag = int(d.argmin())
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            self.corners[self.drag] = [np.clip(x / pw, 0, 1), np.clip(y / ph, 0, 1)]
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None

    def draw(self, pv):
        pw, ph = self.pv_size
        if self.corners is not None:
            pts = (self.corners * np.array([pw, ph])).astype(np.int32)
            col = YELLOW if self.manual else GREEN
            cv2.polylines(pv, [pts], True, col, 3, cv2.LINE_AA)
            if self.manual:
                for p in pts:
                    cv2.circle(pv, tuple(int(v) for v in p), 9, col, -1, cv2.LINE_AA)
            if self.split:
                t = 0.5 + self.offset_frac()
                top = pts[0] + (pts[1] - pts[0]) * t
                bot = pts[3] + (pts[2] - pts[3]) * t
                cv2.line(pv, tuple(int(v) for v in top), tuple(int(v) for v in bot),
                         CYAN, 2, cv2.LINE_AA)
        else:
            self.text(pv, "No page found - press C to set corners by hand", (10, ph - 20), RED)

        lines = [
            f"{self.src.info}",
            f"Mode: {proc.MODE_NAMES[self.mode]}   Split: {'ON' if self.split else 'OFF'}   "
            f"Corners: {'MANUAL' if self.manual else 'AUTO'}",
            f"Pages saved: {self.session.page_count} ({self.session.capture_count} captures)"
            + (f"   AF: {'ON' if self.autofocus else 'OFF'}  Exp: {self.exposure:g}"
               if self.src.is_live else ""),
        ]
        if time.time() < self.status_until:
            lines.append(self.status)
        for i, l in enumerate(lines):
            self.text(pv, l, (10, 24 + 24 * i))

    @staticmethod
    def text(img, s, org, color=(255, 255, 255)):
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

    def capture(self):
        t0 = time.time()
        frame = self.src.read()
        if frame is None:
            return
        if self.corners is None:
            self.say("Warning: no corners found, saving the full photo")
        imgs = proc.process_capture(frame, self.corners, self.split, self.mode,
                                    self.offset_frac())
        paths = self.session.save(imgs, self.split)
        self.say(f"Saved {', '.join(p.name for p in paths)}  "
                 f"({(time.time() - t0) * 1000:.0f} ms)")
        if not self.src.is_live:
            self.src.advance()
            if not self.manual:
                self.corners = None

    def undo(self):
        removed = self.session.undo()
        self.say("Deleted " + ", ".join(p.name for p in removed) if removed
                 else "Nothing to undo")

    def export(self):
        try:
            path, n = export_pdf(self.session.dir)
            self.say(f"PDF with {n} pages -> {path}", 8)
        except Exception as e:
            self.say(f"PDF export failed: {e}", 8)

    def toggle_manual(self):
        self.manual = not self.manual
        if self.manual and self.corners is None:
            self.corners = np.array([[.1, .1], [.9, .1], [.9, .9], [.1, .9]],
                                    dtype=np.float32)
        self.say("Manual: drag the dots. Press R for auto." if self.manual
                 else "Auto corners")

    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        cv2.createTrackbar("Split offset", WIN, 50, 100, lambda v: None)
        last_focus = 128
        if self.src.is_live:
            cv2.createTrackbar("Focus", WIN, 128, 255, lambda v: None)
            self.autofocus = True
            self.src.set_autofocus(True)

        while True:
            frame = self.src.read()
            if frame is None:
                cv2.waitKey(10)
                continue
            pv = self.make_preview(frame)
            if not self.manual:
                self.update_auto(pv)

            if self.src.is_live:
                f = cv2.getTrackbarPos("Focus", WIN)
                if f != last_focus:
                    last_focus = f
                    self.autofocus = False
                    self.src.set_autofocus(False)
                    self.src.set_focus(f)

            self.draw(pv)
            cv2.imshow(WIN, pv)
            k = cv2.waitKey(1) & 0xFF

            if k in (27, ord("q")):
                break
            elif k == 32:
                self.capture()
            elif k == ord("z"):
                self.undo()
            elif k == ord("s"):
                self.split = not self.split
            elif k == ord("m"):
                self.mode = (self.mode + 1) % 3
            elif k == ord("p"):
                self.export()
            elif k == ord("a") and self.src.is_live:
                self.autofocus = not self.autofocus
                self.src.set_autofocus(self.autofocus)
                if not self.autofocus:
                    self.src.set_focus(cv2.getTrackbarPos("Focus", WIN))
            elif k in (ord("e"), ord("E")) and self.src.is_live:
                self.exposure += 1 if k == ord("E") else -1
                self.src.set_exposure(self.exposure)
            elif k == ord("c"):
                self.toggle_manual()
            elif k == ord("r"):
                self.manual, self.corners = False, None
            elif k == ord("n") and not self.src.is_live:
                self.src.advance()
                if not self.manual:
                    self.corners = None
        self.src.close()
        cv2.destroyAllWindows()


def run_batch(args):
    src = FolderSource(args.folder)
    session = Session(args.out)
    mode = {"original": 0, "enhanced": 1, "bw": 2}[args.mode]
    for _ in range(len(src)):
        frame = src.read()
        corners = proc.detect_page(frame)
        imgs = proc.process_capture(frame, corners, not args.single, mode)
        paths = session.save(imgs, not args.single)
        print(f"{src.paths[src.idx].name}: corners={'ok' if corners is not None else 'NONE'} -> "
              + ", ".join(p.name for p in paths))
        src.advance()
    pdf, n = export_pdf(session.dir)
    print(f"PDF ({n} pages): {pdf}")


def pick_camera(args):
    cams = list_cameras()
    if args.list:
        print("Available cameras:", cams or "none")
        sys.exit(0)
    if args.camera is not None:
        return args.camera
    if not cams:
        sys.exit("No camera found. Use --folder <images> for test mode.")
    if len(cams) == 1:
        return cams[0]
    print("Cameras found:", cams)
    return int(input("Select camera number: "))


def main():
    ap = argparse.ArgumentParser(description="Overhead A3 book scanner")
    ap.add_argument("--camera", type=int, help="camera number")
    ap.add_argument("--list", action="store_true", help="list cameras and exit")
    ap.add_argument("--folder", help="test mode: use images from this folder")
    ap.add_argument("--out", default="scans", help="folder to save scans in")
    ap.add_argument("--batch", action="store_true", help="no window, process --folder")
    ap.add_argument("--single", action="store_true", help="batch: do not split pages")
    ap.add_argument("--mode", default="enhanced", choices=["original", "enhanced", "bw"],
                    help="batch: clean-up style")
    args = ap.parse_args()

    if args.batch:
        if not args.folder:
            sys.exit("--batch needs --folder")
        return run_batch(args)

    if args.folder:
        src = FolderSource(args.folder)
    else:
        src = Camera(pick_camera(args))
    App(src, args.out).run()


if __name__ == "__main__":
    main()
```

### `processor.py`

```python
"""Image processing: find the book, straighten, split, clean it.

Corners are stored as numbers between 0 and 1 (not pixels), in this order:
top-left, top-right, bottom-right, bottom-left. This way the same corners work
for the small preview and for the big 4K photo.
"""
import cv2
import numpy as np

MODE_NAMES = ["Original Color", "Enhanced Document", "Clean B&W"]
ORIGINAL, ENHANCED, BW = 0, 1, 2


def order_points(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)],
                     pts[np.argmin(d)],
                     pts[np.argmax(s)],
                     pts[np.argmax(d)]],
                    dtype=np.float32)


def detect_page(frame, min_area_frac=0.15, work_size=640):
    h, w = frame.shape[:2]
    s = work_size / max(h, w)
    small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < min_area_frac * sh * sw:
        return None

    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))

    quad = order_points(quad) / np.array([sw, sh], dtype=np.float32)
    return np.clip(quad, 0, 1)


def warp_page(frame, norm_corners):
    h, w = frame.shape[:2]
    src = order_points(np.asarray(norm_corners) * np.array([w, h], dtype=np.float32))
    tl, tr, br, bl = src
    out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, M, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def split_spread(img, offset_frac=0.0):
    w = img.shape[1]
    x = int(round(w / 2 + offset_frac * w))
    x = max(1, min(w - 1, x))
    return img[:, :x], img[:, x:]


def _white_balance(img):
    sample = img[::8, ::8].reshape(-1, 3).astype(np.float32)
    white = np.percentile(sample, 97, axis=0)
    gain = np.clip(238.0 / np.maximum(white, 1.0), 0.8, 2.2)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def enhance_color(img):
    img = _white_balance(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def enhance_bw(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = (max(gray.shape) // 20) | 1
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    flat = cv2.divide(gray, bg, scale=255)
    block = max(31, (gray.shape[1] // 60) | 1)
    return cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 12)


def enhance(img, mode):
    if mode == ENHANCED:
        return enhance_color(img)
    if mode == BW:
        return enhance_bw(img)
    return img


def process_capture(frame, norm_corners, split, mode, offset_frac=0.0):
    flat = warp_page(frame, norm_corners) if norm_corners is not None else frame
    pages = list(split_spread(flat, offset_frac)) if split else [flat]
    return [enhance(p, mode) for p in pages]
```

### `camera.py`

```python
"""Frame sources: a real UVC webcam (4K MJPG) and a mock image-folder source."""
import sys
import threading
import time
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _backend():
    return cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY


def list_cameras(max_index=6):
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _backend())
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
        cap.release()
    return found


class Camera:
    is_live = True

    def __init__(self, index=0, width=3840, height=2160):
        self.cap = cv2.VideoCapture(index, _backend())
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.info = f"camera {index} @ {self.width}x{self.height}"
        if (self.width, self.height) != (width, height):
            print(f"[warn] Asked for {width}x{height} but camera gave "
                  f"{self.width}x{self.height}.")

        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            with self._cap_lock:
                ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            return self._frame

    def advance(self):
        return True

    def set_autofocus(self, on):
        with self._cap_lock:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if on else 0)

    def set_focus(self, value):
        with self._cap_lock:
            self.cap.set(cv2.CAP_PROP_FOCUS, float(value))

    def get_focus(self):
        with self._cap_lock:
            return self.cap.get(cv2.CAP_PROP_FOCUS)

    def set_exposure(self, value):
        with self._cap_lock:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(value))

    def get_exposure(self):
        with self._cap_lock:
            return self.cap.get(cv2.CAP_PROP_EXPOSURE)

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


class FolderSource:
    is_live = False

    def __init__(self, folder):
        self.paths = sorted(p for p in Path(folder).iterdir()
                            if p.suffix.lower() in IMAGE_EXTS)
        if not self.paths:
            raise RuntimeError(f"No images found in {folder}")
        self.idx = 0
        self._img = None
        self._load()

    def _load(self):
        self._img = cv2.imread(str(self.paths[self.idx]))
        self.info = f"folder mock [{self.idx + 1}/{len(self.paths)}] {self.paths[self.idx].name}"

    def __len__(self):
        return len(self.paths)

    def read(self):
        return self._img

    def advance(self):
        self.idx = (self.idx + 1) % len(self.paths)
        self._load()
        return True

    def set_autofocus(self, on): pass
    def set_focus(self, value): pass
    def get_focus(self): return 0
    def set_exposure(self, value): pass
    def get_exposure(self): return 0
    def close(self): pass
```
