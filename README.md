# Overhead A3 Book Scanner (Prototype)

A Python desktop app that captures a photo of an open register from an overhead
webcam, finds the book, flattens it, splits the two pages, cleans the image, and
compiles all pages into a multi-page PDF.

## Setup

1. Install Python 3.9 or newer.
2. Install the libraries:

```
pip install -r requirements.txt
```

## Run

```
python make_test_images.py                   # make fake test photos (no camera needed)
python main.py --folder test_images          # test mode with the fake photos
python main.py --list                        # show available camera numbers
python main.py --camera 0                    # use a real camera (number 0)
python main.py --folder test_images --batch  # no window: process all images + make PDF
```

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| **Space** | Capture, process and save the page(s) |
| **Z** | Undo (delete the last capture) |
| **S** | Toggle Single page / Dual-page split |
| **M** | Cycle: Original Color / Enhanced Document / Clean B&W |
| **P** | Build one PDF from all pages in this session |
| **A** | Autofocus on/off (live camera only) |
| **E / Shift+E** | Exposure down / up (live camera only) |
| **C** | Manual corner mode: drag the 4 dots with the mouse |
| **R** | Back to automatic corner detection |
| **N** | Skip to the next test image (test mode only) |
| **Q / Esc** | Quit |

Sliders: **Split offset** moves the cut line left or right of the center.
**Focus** sets the focus manually (live camera only).

## Project files

| File | Job |
|------|-----|
| `main.py` | Window, preview, keyboard controls, batch mode |
| `camera.py` | Real camera (4K MJPG) and the fake camera that reads a folder |
| `processor.py` | Find the book, straighten, split, clean the image |
| `session.py` | Dated session folder, sequential saving, undo |
| `pdf_exporter.py` | Join the saved pages into one PDF |
| `make_test_images.py` | Make fake book photos for testing |
| `sample_output/` | Sample PDF made from the test images |

## How it works

1. **Capture:** the camera is set to MJPG at 3840x2160. A small copy of each
   frame is shown as a smooth preview, while the full-size frame is kept for saving.
2. **Find the book:** the frame is turned black and white (Otsu threshold). The
   biggest bright shape is taken as the book, and its 4 corners are found. These
   are shown as a green box. If detection fails, press C and drag the corners.
3. **Straighten:** the 4 corners are stretched into a flat rectangle
   (perspective transform) on the full-size photo.
4. **Split:** the flat image is cut in the middle into `Page_001_L.jpg` and
   `Page_001_R.jpg`. The cut line can be moved with the slider.
5. **Clean:** three modes are available. Original (no change), Enhanced Color
   (white balance + CLAHE contrast on the brightness channel only, so stamps and
   ink keep their color), and Clean B&W (shadow removal + adaptive threshold).
6. **Save and export:** pages are saved as JPEG (quality 95) in
   `scans/session_YYYYMMDD_HHMM/`. The PDF is built with img2pdf, which puts the
   JPEGs in the PDF without re-compressing them.

## Testing status

- Tested in test mode with synthetic 3840x2160 photos (tilted books, uneven light).
- Tested live capture with a laptop camera at 1280x720. The program prints a
  warning when the camera cannot give 4K.
- **Not tested** with a real 4K USB webcam. Focus and exposure controls
  (autofocus, focus, exposure) depend on the camera driver and are untested on hardware.

## Known limitations

- Page curvature near the spine is not corrected. Only the perspective is flattened.
- Saving runs on the main thread and takes about 0.2 seconds per capture. A
  background thread could make it faster.
- Exposure values depend on the camera driver, so the right value must be found by trying.
- The B&W mode can lose very faint pencil text.