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
from collections import deque

import cv2
import numpy as np

import processor as proc
from autocapture import AutoCapture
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
        self.mode = proc.ORIGINAL
        self.corners = None
        self.manual = False
        self.drag = None
        self.pv_size = (PREVIEW_W, PREVIEW_H)
        self.autofocus = True
        self.exposure = source.get_exposure()
        self.status = "Ready - press SPACE to capture"
        self.status_until = 0
        # Auto-capture only makes sense with a live camera (T key turns it on/off).
        self.auto = AutoCapture()
        self.auto.enabled = source.is_live
        # Last few camera frames: at capture time the sharpest one is used.
        self.recent = deque(maxlen=5)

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
        if self.src.is_live:
            lines.append(self.auto.status_text())
        if time.time() < self.status_until:
            lines.append(self.status)
        for i, l in enumerate(lines):
            self.text(pv, l, (10, 24 + 24 * i))

    @staticmethod
    def text(img, s, org, color=(255, 255, 255)):
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

    def capture(self, auto=False):
        t0 = time.time()
        frame = None
        if self.src.is_live and self.recent:
            frame = proc.pick_sharpest(list(self.recent))
        if frame is None:
            frame = self.src.read()
        if frame is None:
            return
        if self.corners is None:
            self.say("Warning: no corners found, saving the full photo")
        imgs = proc.process_capture(frame, self.corners, self.split, self.mode,
                                    self.offset_frac())
        paths = self.session.save(imgs, self.split)
        self.say(f"{'Auto-saved' if auto else 'Saved'} {', '.join(p.name for p in paths)}  "
                 f"({(time.time() - t0) * 1000:.0f} ms)")
        # Teach auto-capture what the page we just saved looked like.
        self.auto.mark_captured()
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
            if not self.recent or frame is not self.recent[-1]:
                self.recent.append(frame)
            pv = self.make_preview(frame)
            if not self.manual:
                self.update_auto(pv)

            # Auto-capture looks at the clean preview (before overlays are drawn).
            if self.src.is_live and self.auto.update(pv):
                self.capture(auto=True)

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
                self.mode = (self.mode + 1) % len(proc.MODE_NAMES)
            elif k == ord("p"):
                self.export()
            elif k == ord("t") and self.src.is_live:
                on = self.auto.toggle()
                self.say("Auto-capture ON" if on else "Auto-capture OFF")
            elif k == ord("h") and self.src.is_live:
                on = self.auto.toggle_skin()
                self.say("Hand check ON" if on else "Hand check OFF")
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
    mode = {"original": proc.ORIGINAL, "enhanced": proc.MENTOR, "bw": proc.BW}[args.mode]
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
    ap.add_argument("--url", help="phone/IP camera stream, e.g. http://192.168.1.5:4747/video")
    ap.add_argument("--folder", help="test mode: use images from this folder")
    ap.add_argument("--out", default="scans", help="folder to save scans in")
    ap.add_argument("--batch", action="store_true", help="no window, process --folder")
    ap.add_argument("--single", action="store_true", help="batch: do not split pages")
    ap.add_argument("--mode", default="original", choices=["original", "enhanced", "bw"],
                    help="batch: clean-up style")
    args = ap.parse_args()

    if args.batch:
        if not args.folder:
            sys.exit("--batch needs --folder")
        return run_batch(args)

    if args.folder:
        src = FolderSource(args.folder)
    elif args.url:
        src = Camera(args.url)
    else:
        src = Camera(pick_camera(args))
    App(src, args.out).run()


if __name__ == "__main__":
    main()
