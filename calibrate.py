"""Blank-page lighting calibration for FORMO Scanner (no Qt needed).

Photograph one plain white sheet filling the frame, then call
calibrate_from_image(img). It measures uneven light and colour tint and
returns suggested clean-up settings plus warnings.
"""
import cv2
import numpy as np


def _page_region(img):
    """Crop to the sheet if it can be found, else to the central 80%."""
    h, w = img.shape[:2]
    try:
        import processor as proc
        quad = proc.detect_page(img)
        if quad is not None:
            flat = proc.warp_page(img, quad)
            fh, fw = flat.shape[:2]
            if fh > 100 and fw > 100:
                # drop 4% at each side so a ragged edge is not counted
                return flat[int(fh * .04):int(fh * .96), int(fw * .04):int(fw * .96)]
    except Exception:
        pass
    return img[int(h * .1):int(h * .9), int(w * .1):int(w * .9)]


def measure_blank_page(img_bgr):
    crop = _page_region(img_bgr)
    small = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    centre = float(np.median(gray[12:36, 16:48]))
    darkest = float(np.percentile(gray, 5))
    unevenness = float(np.clip(1.0 - darkest / max(centre, 1.0), 0, 1))  # 0 = even
    b, g, r = [float(np.median(small[..., i][12:36, 16:48])) for i in range(3)]
    avg = (b + g + r) / 3.0
    tint = float(max(abs(b - avg), abs(g - avg), abs(r - avg)) / max(avg, 1.0))
    full_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clipped = float((full_gray > 250).mean())
    return {"unevenness": unevenness, "gain_needed": centre / max(darkest, 1.0),
            "tint": tint, "tint_bgr": (b, g, r), "brightness": centre,
            "clipped_fraction": clipped}


def suggest(m):
    """Map measurements to config changes and warnings (plain English)."""
    changes, warnings = {}, []
    changes["max_gain"] = float(np.clip(round(m["gain_needed"] * 1.2 * 4) / 4, 1.5, 6.0))
    if m["brightness"] < 120:
        warnings.append("The page is too dark. Add more light, or the picture will look grainy.")
    if m["clipped_fraction"] > 0.02:
        warnings.append("Some parts of the page are too bright (shiny spots). "
                        "Move the lamps to the side or tilt them, then try again. "
                        "Use a plain blank white sheet for this test.")
    if m["unevenness"] > 0.35:
        warnings.append("The light is uneven: one side of the page is much darker. "
                        "Move the lamps so both sides get the same light.")
    return changes, warnings


def calibrate_from_image(img_bgr):
    m = measure_blank_page(img_bgr)
    changes, warnings = suggest(m)
    return m, changes, warnings