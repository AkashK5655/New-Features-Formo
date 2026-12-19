"""Clean-up settings for FORMO Scanner (no Qt needed, so main.py can use it too).

Every number the clean-up modes use lives here. The Settings dialog
(settings_dialog.py) is built from FIELDS, and the values are saved as a small
JSON file so they survive restarts and can be compared with cer_test.py.

Default file location:
    Windows : C:\\Users\\<you>\\.formo_scanner\\enhance_config.json
    others  : ~/.formo_scanner/enhance_config.json
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class EnhanceConfig:
    # --- 1. Shadows / paper (Clean B&W and Original Color darkening) --------
    paper_kernel_frac: float = 0.05   # paper-estimate window, share of long edge
    max_gain: float = 4.0             # biggest brightening allowed in shadows
    # --- 2. Original Color text darkening (opt-in) --------------------------
    original_ink_enabled: bool = False
    gamma: float = 1.3                # >1 darkens mid-greys (faint pen/pencil)
    # --- 3. Size / noise (Clean B&W) -----------------------------------------
    denoise: bool = True
    upscale_max: float = 1.0          # 1.0 = never enlarge
    min_long_side: int = 2200         # only used when upscale_max > 1
    # --- 4. Clean B&W --------------------------------------------------------
    bw_algorithm: str = "WOLF"        # WOLF | SAUVOLA
    bw_k: float = 0.2
    bw_window_scale: float = 0.33     # window = this x DPI
    page_long_edge_in: float = 11.69  # A4 long edge, used to estimate DPI
    # --- 5. Enhanced Document mode (1.0 = off, mentor's pure sharpening) ---
    mentor_gamma: float = 1.0
    # --- 6. Background flattening (Enhanced Document mode only, opt-in) -----
    flatten_enabled: bool = False     # off = page light is left as photographed
    flatten_level: float = 1.0        # 0.0 = no change ... 1.0 = full flattening


# key: (kind, group, label, tip, min, max, step, decimals/choices)
#   kind: "float" | "int" | "bool" | "choice"
FIELDS = [
    ("paper_kernel_frac", "float", "Shadows", "Paper window size",
     "Size of the area used to guess the blank paper colour. Raise it if bold "
     "headings or big stamps look faded. Lower it if shadow edges leave a halo.",
     0.02, 0.15, 0.005, 3),
    ("max_gain", "float", "Shadows", "Maximum shadow lift",
     "How much dark shadow areas may be brightened in Clean B&W (e.g. 4 = four "
     "times). Raise it if the page edge near the book spine is still dark.",
     1.5, 6.0, 0.25, 2),

    ("original_ink_enabled", "bool", "Original Color", "Darken text (Original Color)",
     "Applies the Original Color text darkness below. "
     "Off keeps Original Color mode completely unchanged.",
     None, None, None, None),
    ("gamma", "float", "Original Color", "Text darkness (Original Color)",
     "Original Color mode ONLY, and only when Darken text is on. Does not affect "
     "Enhanced Document. Higher = faint pen and pencil get darker.",
     1.0, 2.0, 0.05, 2),

    ("mentor_gamma", "float", "Enhanced Document", "Text darkness (Enhanced Doc)",
     "Enhanced Document mode ONLY. 1.0 = off (mentor's pure sharpening). "
     "Try 1.2 to 1.4 for faint writing. Lower it if small letters fill in.",
     1.0, 2.0, 0.05, 2),
    ("flatten_enabled", "bool", "Enhanced Document", "Flatten background (even out light)",
     "Enhanced Document mode ONLY. Evens out shadows, a dark book gutter and "
     "one side being brighter. Changes only brightness, never the letters. "
     "Off = the light is left as photographed.",
     None, None, None, None),
    ("flatten_level", "float", "Enhanced Document", "Flatten level",
     "Only used when Flatten background is ticked. 0.0 = no change, 1.0 = full "
     "flattening. Lower it (for example 0.5) if a seal, a stamp or faint ink "
     "looks washed out.",
     0.0, 1.0, 0.05, 2),

    ("denoise", "bool", "Size and noise", "Remove camera noise",
     "Light noise clean-up on small images (Clean B&W).", None, None, None, None),
    ("upscale_max", "float", "Size and noise", "Enlarge small pages (max x)",
     "1.0 = never enlarge. Enlarging adds no real detail and makes files bigger.",
     1.0, 2.5, 0.1, 1),
    ("min_long_side", "int", "Size and noise", "Enlarge up to (pixels)",
     "Used only when enlarge is above 1.0.", 1500, 3500, 100, None),

    ("bw_algorithm", "choice", "Black and white", "Method",
     "Wolf or Sauvola: both adapt to uneven light and keep faint text.",
     None, None, None, ["WOLF", "SAUVOLA"]),
    ("bw_k", "float", "Black and white", "Sensitivity (k)",
     "Raise (0.3 to 0.4) if you see dots in the background. Lower if faint "
     "strokes break up.", 0.05, 0.6, 0.05, 2),
    ("bw_window_scale", "float", "Black and white", "Window (x DPI)",
     "Local window size. Raise it if thick letters come out hollow.",
     0.15, 0.8, 0.01, 2),
    ("page_long_edge_in", "float", "Black and white", "Page long edge (inches)",
     "A4 = 11.69, A3 = 16.54. Used to estimate DPI.", 6.0, 20.0, 0.01, 2),

]


def default_path() -> Path:
    return Path.home() / ".formo_scanner" / "enhance_config.json"


def clamp(cfg: EnhanceConfig) -> EnhanceConfig:
    """Force every value into its allowed range / type."""
    for key, kind, _g, _l, _t, lo, hi, _s, extra in FIELDS:
        v = getattr(cfg, key)
        if kind in ("float", "int"):
            v = float(v)
            v = min(max(v, lo), hi)
            setattr(cfg, key, int(round(v)) if kind == "int" else v)
        elif kind == "bool":
            setattr(cfg, key, bool(v))
        elif kind == "choice":
            if v not in extra:
                setattr(cfg, key, getattr(EnhanceConfig(), key))
    return cfg


def from_dict(d: dict) -> EnhanceConfig:
    """Unknown keys (e.g. settings from older versions) are ignored."""
    names = {f.name for f in fields(EnhanceConfig)}
    cfg = EnhanceConfig(**{k: v for k, v in d.items() if k in names})
    return clamp(cfg)


def load(path: str | Path | None = None) -> EnhanceConfig:
    """Load settings; a missing or damaged file gives the defaults."""
    p = Path(path) if path else default_path()
    try:
        return from_dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return EnhanceConfig()


def save(cfg: EnhanceConfig, path: str | Path | None = None) -> Path:
    p = Path(path) if path else default_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(clamp(cfg)), indent=2), encoding="utf-8")
    return p