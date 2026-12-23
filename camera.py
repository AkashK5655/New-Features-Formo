"""Frame sources: a real UVC webcam (4K MJPG), a network stream (phone camera), and a mock image-folder source."""
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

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
        # `index` is a camera number (int) or a stream address (str), e.g.
        # "http://192.168.1.5:4747/video" for a phone running DroidCam / IP Webcam.
        self.is_stream = isinstance(index, str)
        if self.is_stream:
            self.cap = cv2.VideoCapture(index, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"Could not open stream {index}\n"
                    "Check the phone app is running, the IP/port are right, "
                    "and the PC and phone are on the same Wi-Fi.")
            # Wait briefly for the first frame so we know the real size.
            for _ in range(100):
                ok, frame = self.cap.read()
                if ok:
                    self.width, self.height = frame.shape[1], frame.shape[0]
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError(f"Stream {index} opened but sent no picture.")
            self.info = f"stream @ {self.width}x{self.height}"
        else:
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

    # Focus/exposure only work on real UVC cameras; a phone stream is
    # controlled in the phone app, so these are ignored for streams.
    def set_autofocus(self, on):
        if self.is_stream:
            return
        with self._cap_lock:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if on else 0)

    def set_focus(self, value):
        if self.is_stream:
            return
        with self._cap_lock:
            self.cap.set(cv2.CAP_PROP_FOCUS, float(value))

    def get_focus(self):
        if self.is_stream:
            return 0
        with self._cap_lock:
            return self.cap.get(cv2.CAP_PROP_FOCUS)

    def lock_focus(self, value=None):
        """Switch autofocus off and hold one focus value (default: the current one).

        Returns the value the camera reports afterwards, or None for a stream.
        Compare it with `value` to see whether the driver really accepted it.
        """
        if self.is_stream:
            return None
        if value is None:
            value = self.get_focus()
        self.set_autofocus(False)
        self.set_focus(value)
        time.sleep(0.2)
        return self.get_focus()

    # ---- focus search (run it in a background thread: it takes ~10 s) -----
    @staticmethod
    def _sharp(frame):
        """Clarity of the middle of a frame (variance of the Laplacian)."""
        h, w = frame.shape[:2]
        g = cv2.cvtColor(frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4], cv2.COLOR_BGR2GRAY)
        if g.shape[1] > 960:                       # smaller picture = faster sweep
            g = cv2.resize(g, (960, max(1, int(g.shape[0] * 960 / g.shape[1]))),
                           interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(g, cv2.CV_32F).var())

    def _fresh_frames(self, n, timeout=1.5):
        """Collect n brand-new frames from the camera thread."""
        out, last, end = [], self.read(), time.time() + timeout
        while len(out) < n and time.time() < end:
            f = self.read()
            if f is not None and f is not last:
                out.append(f)
                last = f
            else:
                time.sleep(0.01)
        return out

    def _sharp_at(self, value, settle=0.35, n=3):
        """Move the lens to `value`, wait until it settles, return the average clarity."""
        self.set_focus(value)
        time.sleep(settle)
        self._fresh_frames(2)                      # drop frames that still show the old focus
        frames = self._fresh_frames(n)
        if not frames:
            return None
        return float(np.mean([self._sharp(f) for f in frames]))

    def autofocus_once(self, timeout=8.0):
        """Let the camera focus by itself, wait until the picture is steady, then hold it.

        The camera's own autofocus knows the right focus value for this distance (on the
        EMEET C950 it can be well above 255), so we do NOT guess a value: we switch
        autofocus off and keep the lens where it is. If the picture gets blurry after
        that, the value is written back once. If it still is not sharp, autofocus is
        switched back on, so the picture is never left blurry.

        Returns (focus_value, sharpness_with_autofocus, sharpness_after_lock) or None.
        """
        if self.is_stream:
            return None
        self.set_autofocus(True)
        time.sleep(0.8)
        last, stable, end = None, 0, time.time() + timeout
        while time.time() < end:
            fr = self._fresh_frames(2, timeout=1.0)
            if not fr:
                continue
            s = self._sharp(fr[-1])
            if last is not None and abs(s - last) <= 0.04 * max(last, 1e-6):
                stable += 1
            else:
                stable = 0
            last = s
            if stable >= 4:                       # clarity has stopped changing
                break
            time.sleep(0.15)
        s_af = last
        if s_af is None:
            return None
        value = self.get_focus()
        self.set_autofocus(False)
        time.sleep(0.5)

        def clarity():
            fr = self._fresh_frames(3)
            return float(np.mean([self._sharp(f) for f in fr])) if fr else None

        s_after = clarity()
        if s_after is None or s_after < 0.7 * s_af:     # the lens moved when autofocus went off
            self.set_focus(value)
            time.sleep(0.6)
            s_after = clarity()
            if s_after is None or s_after < 0.7 * s_af:
                self.set_autofocus(True)                # could not hold it: stay in autofocus
                return None
        return float(value), s_af, s_after

    def find_best_focus(self, span=90, step=10):
        """Autofocus once, then check values around it and keep the sharpest.

        The search is centred on the value the camera itself found, so it works whatever
        the camera's focus scale is. If no value we set is as sharp as the camera's own
        autofocus (the driver does not accept it), the autofocus result is used instead.
        Returns the focus value, or None if the focus could not be held.
        """
        if self.is_stream:
            return None
        r = self.autofocus_once()
        if r is None:
            return None
        v0, s_af = int(round(r[0])), r[2]
        scores = {}
        for v in range(max(0, v0 - span), v0 + span + 1, step):
            s = self._sharp_at(v)
            if s is not None:
                scores[v] = s
        if scores:
            best = max(scores, key=scores.get)
            if scores[best] >= 0.97 * s_af:
                self.set_focus(best)
                return int(best)
        r2 = self.autofocus_once()                    # sweep could not match autofocus
        return None if r2 is None else int(round(r2[0]))

    def set_exposure(self, value):
        if self.is_stream:
            return
        with self._cap_lock:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(value))

    def get_exposure(self):
        if self.is_stream:
            return 0
        with self._cap_lock:
            return self.cap.get(cv2.CAP_PROP_EXPOSURE)

    def _brightness(self, n=3):
        """Average brightness (0-255) of a few brand-new frames, or None."""
        frames = self._fresh_frames(n)
        if not frames:
            return None
        return float(np.mean([cv2.cvtColor(f[::8, ::8], cv2.COLOR_BGR2GRAY).mean()
                              for f in frames]))

    def lock_exposure(self, on, max_steps=8):
        """on=True: freeze the brightness where it is now. on=False: back to automatic.

        While auto exposure runs, many webcams report a wrong exposure value, so
        simply re-using it can lock a much brighter/darker picture. Instead we
        measure the brightness first, switch to manual, and step the exposure
        until the picture is as bright as it was. Takes about 1-5 seconds.
        Returns (exposure, brightness_before, brightness_after) or None.
        """
        if self.is_stream:
            return None
        if not on:
            with self._cap_lock:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)   # 0.75 = automatic
            return None
        target = self._brightness()
        with self._cap_lock:
            exp = int(round(self.cap.get(cv2.CAP_PROP_EXPOSURE)))
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)       # 0.25 = manual (DirectShow)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(exp))
        if target is None:
            return exp, None, None
        best_err, best_exp, best_b, prev_sign = None, exp, None, 0
        for _ in range(max_steps):
            time.sleep(0.35)
            self._fresh_frames(2)                  # drop frames from the old exposure
            b = self._brightness()
            if b is None:
                break
            err = b - target
            if best_err is None or abs(err) < best_err:
                best_err, best_exp, best_b = abs(err), exp, b
            if abs(err) <= max(6.0, 0.06 * target):
                break                              # close enough
            sign = 1 if err > 0 else -1
            if prev_sign and sign != prev_sign:
                break                              # passed the target: keep the closer one
            prev_sign = sign
            exp -= sign                            # too bright -> shorter, too dark -> longer
            if not -13 <= exp <= 0:                # DirectShow range (log2 seconds)
                break
            with self._cap_lock:
                self.cap.set(cv2.CAP_PROP_EXPOSURE, float(exp))
        with self._cap_lock:
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(best_exp))
        return best_exp, target, best_b

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


class FolderSource:
    is_live = False

    PDF_DPI = 300                         # render PDF pages like a 300 dpi scan

    def __init__(self, folder):
        # Each item is (path, page): page is None for a picture, a 0-based page
        # number for a PDF. Every PDF page counts as one test image.
        self.items = []
        self._pdfs = {}                   # open PDF documents, by path
        skipped = []
        for p in sorted(Path(folder).iterdir()):
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                self.items.append((p, None))
            elif ext == ".pdf":
                try:
                    n = len(self._pdf(p))
                except Exception as e:
                    skipped.append(f"{p.name} ({e})")
                    continue
                self.items.extend((p, i) for i in range(n))
        if not self.items:
            extra = f" Could not read: {', '.join(skipped)}" if skipped else ""
            raise RuntimeError(f"No images or PDF pages found in {folder}.{extra}")
        self.paths = [p for p, _ in self.items]   # kept for older callers
        self.idx = 0
        self._img = None
        self._load()

    def _pdf(self, path):
        doc = self._pdfs.get(path)
        if doc is None:
            try:
                import pypdfium2 as pdfium
            except ImportError:
                raise RuntimeError("PDF support needs: pip install pypdfium2")
            doc = pdfium.PdfDocument(str(path))
            self._pdfs[path] = doc
        return doc

    def _render_pdf_page(self, path, page_no):
        page = self._pdf(path)[page_no]
        try:
            pil = page.render(scale=self.PDF_DPI / 72).to_pil().convert("RGB")
        finally:
            page.close()
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def _load(self):
        path, page = self.items[self.idx]
        if page is None:
            self._img = cv2.imread(str(path))
            name = path.name
        else:
            try:
                self._img = self._render_pdf_page(path, page)
            except Exception:
                self._img = None
            name = f"{path.name} p{page + 1}/{len(self._pdf(path))}"
        self.info = f"folder mock [{self.idx + 1}/{len(self.items)}] {name}"

    def __len__(self):
        return len(self.items)

    def read(self):
        return self._img

    def advance(self):
        self.idx = (self.idx + 1) % len(self.items)
        self._load()
        return True

    def set_autofocus(self, on): pass
    def set_focus(self, value): pass
    def get_focus(self): return 0
    def lock_focus(self, value=None): return None
    def autofocus_once(self, *a, **k): return None
    def find_best_focus(self, *a, **k): return None
    def set_exposure(self, value): pass
    def lock_exposure(self, on): pass
    def get_exposure(self): return 0

    def close(self):
        for doc in self._pdfs.values():
            try:
                doc.close()
            except Exception:
                pass
        self._pdfs.clear()