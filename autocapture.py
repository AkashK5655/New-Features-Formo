"""Auto-capture: save a page by itself when the book is still and the page changed.

How it works (simple version):
  1. Every preview frame is shrunk and compared with the previous one.
     A big difference = something is moving (hand, page turning).
  2. After any movement the scanner is "armed".
  3. When the picture then stays still for `still_secs`, no hand is visible,
     and the page looks different from the last saved page -> capture.

The first page is always taken by pressing SPACE (this also teaches the
scanner what "no hand" looks like for your paper colour).
"""
import time

import cv2
import numpy as np

WORK_W = 256  # width the preview is shrunk to for comparison


class AutoCapture:
    def __init__(self, still_secs=0.7, motion_thresh=2.0, change_thresh=2.5,
                 min_gap=1.0, skin_margin=0.03, use_skin=True):
        self.still_secs = still_secs        # how long the picture must be still
        self.motion_thresh = motion_thresh  # mean pixel change that counts as movement
        self.change_thresh = change_thresh  # how different a new page must look
        self.min_gap = min_gap              # minimum seconds between two captures
        self.skin_margin = skin_margin      # extra skin-colour area allowed vs last capture
        self.use_skin = use_skin
        self.enabled = True
        self.reset()

    def reset(self):
        self.prev = None
        self.ref = None          # small gray picture of the last saved page
        self.ref_skin = 0.0      # skin-colour share when the last page was saved
        self.armed = False       # becomes True after movement
        self.still_since = None
        self.last_capture_t = 0.0
        self.motion = 0.0
        self.state = "waiting"
        self._last_gray = None
        self._last_skin = 0.0

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _small(pv):
        h, w = pv.shape[:2]
        s = WORK_W / float(w)
        small = cv2.resize(pv, (WORK_W, max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        return small, gray

    @staticmethod
    def _skin_fraction(small_bgr):
        ycrcb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        return float(np.count_nonzero(mask)) / mask.size

    # ---- main entry points ---------------------------------------------
    def update(self, pv, now=None):
        """Call once per preview frame. Returns True when a capture should happen."""
        now = time.time() if now is None else now
        if not self.enabled:
            self.state = "off"
            return False

        small, gray = self._small(pv)
        self._last_gray = gray
        self._last_skin = self._skin_fraction(small) if self.use_skin else 0.0

        if self.prev is None or self.prev.shape != gray.shape:
            self.prev = gray
            self.state = "waiting"
            return False

        self.motion = float(cv2.absdiff(gray, self.prev).mean())
        self.prev = gray

        if self.motion > self.motion_thresh:
            self.still_since = None
            self.armed = True
            self.state = "movement"
            return False

        if self.still_since is None:
            self.still_since = now
        held = now - self.still_since

        if not self.armed:
            self.state = "ready (turn the page, or press SPACE)"
            return False
        if self.use_skin and self._last_skin > self.ref_skin + self.skin_margin:
            self.state = "hand in view - waiting"
            return False
        if held < self.still_secs:
            self.state = f"hold still {held:.1f}/{self.still_secs:.1f}s"
            return False
        if self.ref is not None and self.ref.shape == gray.shape:
            if float(cv2.absdiff(gray, self.ref).mean()) < self.change_thresh:
                self.state = "same page as last capture"
                return False
        if now - self.last_capture_t < self.min_gap:
            self.state = "cooling down"
            return False

        self.state = "capturing"
        return True

    def mark_captured(self, now=None):
        """Call after ANY capture (auto or SPACE). Remembers what the saved page looked like."""
        now = time.time() if now is None else now
        if self._last_gray is not None:
            self.ref = self._last_gray.copy()
            self.ref_skin = self._last_skin
        self.armed = False
        self.still_since = None
        self.last_capture_t = now

    def toggle(self):
        self.enabled = not self.enabled
        self.reset()
        return self.enabled

    def toggle_skin(self):
        self.use_skin = not self.use_skin
        return self.use_skin

    def status_text(self):
        if not self.enabled:
            return "Auto-capture: OFF (T to turn on)"
        hand = "" if self.use_skin else "  [hand check OFF]"
        return f"Auto-capture: {self.state}{hand}"