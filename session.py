"""Makes a dated folder, saves pages one by one, and can undo the last save."""
from datetime import datetime
from pathlib import Path

import cv2

JPEG_QUALITY = 95  # 95 = very good quality


class Session:
    def __init__(self, root="scans"):
        # Folder name example: scans/session_20261115_1930
        base = Path(root) / datetime.now().strftime("session_%Y%m%d_%H%M")
        path, n = base, 1
        while path.exists():  # if the name already exists, add _2, _3 ...
            n += 1
            path = Path(f"{base}_{n}")
        path.mkdir(parents=True)
        self.dir = path
        self._captures = []  # one entry for every Space press

    @property
    def capture_count(self):
        return len(self._captures)

    @property
    def page_count(self):
        return sum(len(c) for c in self._captures)

    def save(self, images, split):
        """Save 1 or 2 images. Names: Page_001_L.jpg, Page_001_R.jpg (or Page_001.jpg)."""
        n = len(self._captures) + 1
        if split and len(images) == 2:
            names = [f"Page_{n:03d}_L.jpg", f"Page_{n:03d}_R.jpg"]
        else:
            names = [f"Page_{n:03d}.jpg"]
        paths = []
        for img, name in zip(images, names):
            p = self.dir / name
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            paths.append(p)
        self._captures.append(paths)
        return paths

    def undo(self):
        """Delete the files from the last capture."""
        if not self._captures:
            return None
        paths = self._captures.pop()
        for p in paths:
            p.unlink(missing_ok=True)
        return paths