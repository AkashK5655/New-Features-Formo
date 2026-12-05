"""Frame sources: a real UVC webcam (4K MJPG), a network stream (phone camera), and a mock image-folder source."""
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

    def lock_exposure(self, on):
        """on=True: freeze the brightness where it is now. on=False: back to automatic."""
        if self.is_stream:
            return
        with self._cap_lock:
            if on:
                cur = self.cap.get(cv2.CAP_PROP_EXPOSURE)
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # 0.25 = manual (DirectShow)
                self.cap.set(cv2.CAP_PROP_EXPOSURE, float(cur))
            else:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)   # 0.75 = automatic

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
    def lock_exposure(self, on): pass
    def get_exposure(self): return 0
    def close(self): pass