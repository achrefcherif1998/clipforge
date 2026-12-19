"""Hook text fitting and measurement using the real libass renderer.

Everything here measures what ffmpeg/libass actually draws: the hook is
rendered onto a solid green canvas and the bounding box of non-green pixels
(text + outline + opaque box) is measured. The same function is used to fit
the hook before rendering and to check it afterwards in `clipforge verify`.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .util import ROOT, load_config

logger = logging.getLogger(__name__)

OUT_W, OUT_H = 1080, 1920
HOOK_X, HOOK_Y = OUT_W // 2, int(OUT_H * 0.08)
EDGE_MARGIN = 40            # hook bbox must stay >= 40 px from both edges
FIT_MAX_W = 960             # fit target (stricter than the verify limit of 1000)
GREEN_TOL = 40


def ffmpeg_bin() -> str:
    """Configured ffmpeg if it exists on this machine, else ffmpeg on PATH."""
    try:
        p = load_config()["paths"]["ffmpeg"]
        if Path(p).exists():
            return p
    except Exception:  # noqa: BLE001 - config optional here
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


def font_path(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["captions"]["font"]


def ass_font_name(path: Path) -> str:
    """Full font name libass can match (e.g. 'Montserrat ExtraBold').

    The ASS Fontname must be a font name, not a file name; with a file name
    libass silently falls back to a default font.
    """
    from PIL import ImageFont

    family, style = ImageFont.truetype(str(path), 20).getname()
    return family if style in ("Regular", "") else f"{family} {style}"


def hook_style_line(font_name: str, size: int) -> str:
    """Single source of truth for the Hook style (used by captions + measurement)."""
    return (
        f"Style: Hook,{font_name},{size},"
        "&H00FFFFFF,&H000000FF,&H80000000,&H80000000,0,0,0,0,"
        "100,100,0,0,3,4,3,8,10,10,30,1"
    )


def _esc(p: Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument."""
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def render_ass_frame(ass_file: Path, t: float, out_png: Path) -> bool:
    """Render an .ass file onto a green 1080x1920 canvas and save the frame at time t."""
    fonts = font_path().parent
    vf = f"ass=filename='{_esc(ass_file)}':fontsdir='{_esc(fonts)}'"
    cmd = [
        ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=0x00FF00:s={OUT_W}x{OUT_H}:r=10:d={t + 0.5:.2f}",
        "-vf", vf, "-ss", f"{t:.2f}", "-frames:v", "1", "-y", str(out_png),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not out_png.exists():
        logger.warning("libass render failed: %s", r.stderr.strip()[:300])
        return False
    return True


def non_green_bbox(png: Path, y0: int = 0, y1: int = OUT_H) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of non-green pixels inside rows [y0, y1), or None if empty."""
    a = np.asarray(Image.open(png).convert("RGB"), dtype=np.int16)[y0:y1]
    mask = (np.abs(a[..., 0]) > GREEN_TOL) | (np.abs(a[..., 1] - 255) > GREEN_TOL) | (a[..., 2] > GREEN_TOL)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()) + y0, int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def _hook_ass(font_name: str, size: int, text: str) -> str:
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {OUT_W}", f"PlayResY: {OUT_H}",
        "ScaledBorderAndShadow: yes", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        hook_style_line(font_name, size), "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 0,0:00:00.00,0:00:05.00,Hook,,0,0,0,,{{\\an8\\pos({HOOK_X},{HOOK_Y})}}{text}",
        "",
    ])


@lru_cache(maxsize=512)
def measure_hook(text: str, size: int, font_name: str) -> tuple[int, int] | None:
    """Rendered bbox (x, w) of hook text (may contain \\N) at a font size."""
    tmp = Path(tempfile.mkdtemp(prefix="hookfit_"))
    try:
        ass = tmp / "h.ass"
        ass.write_text(_hook_ass(font_name, size, text), encoding="utf-8")
        png = tmp / "h.png"
        if not render_ass_frame(ass, 1.0, png):
            return None
        bb = non_green_bbox(png)
        return (bb[0], bb[2]) if bb else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fit_hook(text: str, font_name: str, max_size: int = 96, min_size: int = 48,
             max_w: int = FIT_MAX_W) -> tuple[int, str]:
    """Pick a 1- or 2-line layout and the largest font size whose real width ≤ max_w.

    Returns (font_size, ass_text) where ass_text uses \\N for the line break.
    """
    words = text.split()
    layouts = [text] + [
        " ".join(words[:i]) + "\\N" + " ".join(words[i:]) for i in range(1, len(words))
    ]

    def width(layout: str, size: int) -> int:
        m = measure_hook(layout, size, font_name)
        if m is None:
            raise RuntimeError("hook measurement failed (libass render error)")
        return m[1]

    # Single line if it fits at full size; else the most balanced 2-line split.
    if width(layouts[0], max_size) <= max_w:
        return max_size, layouts[0]
    two_line = layouts[1:] or layouts
    best = min(two_line, key=lambda lay: width(lay, max_size))
    w = width(best, max_size)
    size = max(min_size, min(max_size, int(max_size * max_w / w)))
    while size > min_size and width(best, size) > max_w:
        size -= 2
    if width(best, size) > max_w:
        logger.warning("hook %r still %dpx wide at min size %d", text, width(best, size), size)
    return size, best
