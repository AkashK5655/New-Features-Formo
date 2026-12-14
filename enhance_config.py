"""Enhancement settings for FORMO Scanner (no Qt needed, so main.py can use it too).

Every number the enhancement uses lives here. The Settings dialog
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
    # --- 1. Shadows / paper -------------------------------------------------
    paper_kernel_frac: float = 0.05   # paper-estimate window, share of long edge
    max_gain: float = 4.0             # biggest brightening allowed in shadows
    white_background: bool = True     # neutral white paper (removes yellow tint)
    paper_white_cap: int = 240        # brightness at/above this becomes pure white
    keep_paper_tone: bool = False     # keep original colours (no white paper / colour boost)
    # --- 2. Ink darkness (levels + gamma) -----------------------------------
    ink_enabled: bool = True
    original_ink_enabled: bool = False  # opt-in text darkening in Original Color mode
    gamma: float = 1.3                # >1 darkens mid-greys (faint pen/pencil)
    black_pct: float = 0.5            # darkest-ink percentile
    white_pct: float = 90.0           # paper percentile
    max_black: int = 110              # never treat anything brighter as "black"
    # --- 3. Sharpening -------------------------------------------------------
    sharpen: str = "mild"             # off | mild | strong | custom
    sharpen_amount: float = 0.4       # used only when sharpen == "custom"
    sharpen_sigma: float = 0.0        # 0 = automatic (scales with resolution)
    sharpen_threshold: int = 4        # ignore tiny differences (paper grain)
    # --- 4. Colour -----------------------------------------------------------
    chroma_boost: float = 1.3         # 1.0 = off
    # --- 5. Size / noise -----------------------------------------------------
    denoise: bool = True
    upscale_max: float = 1.0          # 1.0 = never enlarge (was 2.5)
    min_long_side: int = 2200         # only used when upscale_max > 1
    # --- 6. Clean B&W --------------------------------------------------------
    bw_algorithm: str = "WOLF"        # WOLF | SAUVOLA
    bw_k: float = 0.2
    bw_window_scale: float = 0.33     # window = this x DPI
    page_long_edge_in: float = 11.69  # A4 long edge, used to estimate DPI
    # --- 7. Optional deep-learning cleaning (off by default) -----------------
    deep_enabled: bool = False


SHARPEN_PRESETS = {"off": 0.0, "mild": 0.4, "strong": 0.8}
SHARPEN_MAX = 0.8   # halos start above this (mentor's notes)

# key: (kind, group, label, tip, min, max, step, decimals/choices)
#   kind: "float" | "int" | "bool" | "choice"
FIELDS = [
    ("paper_kernel_frac", "float", "Shadows", "Paper window size",
     "Size of the area used to guess the blank paper colour. Raise it if bold "
     "headings or big stamps look faded. Lower it if shadow edges leave a halo.",
     0.02, 0.15, 0.005, 3),
    ("max_gain", "float", "Shadows", "Maximum shadow lift",
     "How much dark shadow areas may be brightened (e.g. 4 = four times). "
     "Raise it if the page edge near the book spine is still dark.",
     1.5, 6.0, 0.25, 2),
    ("white_background", "bool", "Shadows", "White paper (remove tint)",
     "Makes the paper neutral white. Turn off to keep the natural paper colour.",
     None, None, None, None),
    ("paper_white_cap", "int", "Shadows", "Paper white level",
     "Anything brighter than this becomes pure white. Lower = cleaner white, "
     "but very faint text can disappear.",
     200, 254, 1, None),
    ("keep_paper_tone", "bool", "Shadows", "Keep original colours",
     "Removes shadows and darkens ink, but never changes colours: paper, desk "
     "and stamps keep their own colour. White paper and Colour strength are "
     "ignored while this is on.",
     None, None, None, None),

    ("ink_enabled", "bool", "Ink darkness", "Darken ink",
     "Turns the darkness curve on or off.", None, None, None, None),
    ("original_ink_enabled", "bool", "Ink darkness", "Darken text in Original Color",
     "Applies the Darkness (gamma) setting to text in Original Color mode. "
     "Off keeps that mode completely unchanged.",
     None, None, None, None),
    ("gamma", "float", "Ink darkness", "Darkness (gamma)",
     "Higher = faint pen and pencil get darker. Lower it if small letters start "
     "to fill in.",
     1.0, 2.0, 0.05, 2),
    ("black_pct", "float", "Ink darkness", "Black point (%)",
     "Darkest ink share. Raise if the darkest ink is not black yet. Lower if "
     "dark photos or logos get crushed.",
     0.0, 5.0, 0.1, 1),
    ("white_pct", "float", "Ink darkness", "White point (%)",
     "Paper share. Rarely needs a change.", 70.0, 99.0, 1.0, 0),
    ("max_black", "int", "Ink darkness", "Black limit",
     "Brightness above this is never treated as black. Protects pages with "
     "very little ink.", 40, 160, 5, None),

    ("sharpen", "choice", "Sharpening", "Sharpen level",
     "Off, Mild, Strong, or Custom (use the amount below).",
     None, None, None, ["off", "mild", "strong", "custom"]),
    ("sharpen_amount", "float", "Sharpening", "Custom amount",
     "Used only when level is Custom. Above 0.8 can draw white halos around "
     "letters, so it is capped at 0.8.", 0.0, 0.8, 0.05, 2),
    ("sharpen_sigma", "float", "Sharpening", "Detail size (0 = auto)",
     "Size of detail that gets sharpened. 0 picks it from the image size.",
     0.0, 4.0, 0.1, 1),
    ("sharpen_threshold", "int", "Sharpening", "Ignore small changes",
     "Raise it if paper grain or camera noise gets sharpened. Lower it if "
     "faint strokes do not get sharpened.", 0, 20, 1, None),

    ("chroma_boost", "float", "Colour", "Colour strength",
     "1.0 = natural. Higher makes ink and stamps more vivid. Paper stays white.",
     1.0, 2.0, 0.05, 2),

    ("denoise", "bool", "Size and noise", "Remove camera noise",
     "Light noise clean-up on small images.", None, None, None, None),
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

    ("deep_enabled", "bool", "Optional AI cleaning", "Use deep-learning clean-up",
     "Needs the rapid-undistorted package. Slower. Experimental; "
     "check results before using.", None, None, None, None),
]

PRESETS = {
    "Recommended (default)": {},
    "Gentle": {"gamma": 1.15, "sharpen": "off", "chroma_boost": 1.15,
               "paper_white_cap": 245},
    "Strong (faint originals)": {"gamma": 1.5, "sharpen": "strong",
                                 "chroma_boost": 1.4, "paper_white_cap": 232,
                                 "black_pct": 1.0},
}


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
    names = {f.name for f in fields(EnhanceConfig)}
    cfg = EnhanceConfig(**{k: v for k, v in d.items() if k in names})
    return clamp(cfg)


def preset(name: str) -> EnhanceConfig:
    d = asdict(EnhanceConfig())
    d.update(PRESETS.get(name, {}))
    return from_dict(d)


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


def sharpen_amount(cfg: EnhanceConfig) -> float:
    if cfg.sharpen == "custom":
        return min(max(cfg.sharpen_amount, 0.0), SHARPEN_MAX)
    return SHARPEN_PRESETS.get(cfg.sharpen, 0.4)