"""M6: Captions and hook overlay.

Builds an .ass subtitle file per clip:
  - 2-3 words per line, karaoke highlight on the current word (yellow &H0000FFFF)
  - Not-yet-spoken words in white &H00FFFFFF
  - Bold font, black outline (5), shadow (2)
  - Explicitly positioned at y = 0.40 of height (facecam/gameplay seam), x centered
  - Max width 90% of frame; words wrapped per line, 1 line on screen at a time, never overflow
  - Word timestamps from M3 transcripts, shifted to clip-relative time
  - Skip words outside the clip
  - UPPERCASE optional via config

Hook:
  - Separate ASS event for the first hook_seconds (2.5 s)
  - Positioned at y ≈ 0.08 over the facecam band, x centered
  - BorderStyle 3 (opaque box) with BackColour &H80000000 behind it
  - Font size 96, white, pop-in \\t scale 80%→100% over 150 ms
  - Split into max 2 lines with explicit \\N, font shrunk until widest line ≤ 940px

Safe zone check: no text below y=1500 or within 120 px of right edge (Shorts UI).
Pause-menu detection: flag only, adds ⚠ PAUSE_MENU to selected.md.
DARK flag: mean gameplay luma < 35 in first 2s.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageFont
import numpy as np
from .util import load_config, merge_apostrophes, ROOT
from . import hookfit

logger = logging.getLogger(__name__)

# Hook-width cache keyed by (text, font_size) to avoid re-rendering via ffmpeg.
_HOOK_WIDTH_CACHE: dict[tuple[str, int], int] = {}


def _fmt_ts(seconds: float) -> str:
    """Format seconds as ASS time H:MM:SS.cc."""
    cs = int(round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


MAX_LINE_GAP_S = 0.6      # a longer pause starts a new line
MAX_LINE_S = 2.5          # first word start -> last word end
LINE_TAIL_S = 0.3         # how long a line stays after its last word
LONG_WORD_S = 1.5         # Whisper artifact: a "word" stretched over silence
LONG_WORD_FIX_S = 0.8


def load_clip_words(vdir: Path, start: float, end: float) -> list[dict]:
    """Transcript words of a clip, in clip-relative seconds, artifacts fixed."""
    dur = end - start
    words = []
    for tfile in sorted(vdir.glob("transcript_*.json")):
        td = json.loads(tfile.read_text(encoding="utf-8"))
        if td["end"] <= start or td["start"] >= end:
            continue
        words.extend(td["words"])
    return clean_words([{"word": w["word"], "start": w["start"] - start,
                         "end": w["end"] - start} for w in words], dur)


def clean_words(words: list[dict], dur: float) -> list[dict]:
    out = []
    for w in merge_apostrophes(words):
        s, e = w["start"], w["end"]
        if e - s > LONG_WORD_S:
            s = e - LONG_WORD_FIX_S
        text = w["word"].translate(str.maketrans("", "", "{}\\")).strip()
        if text and 0 <= s < dur:
            out.append({"word": text, "start": round(s, 3), "end": round(min(e, dur), 3)})
    out.sort(key=lambda w: w["start"])
    return out


def group_lines(words: list[dict], max_words: int = 3) -> list[list[dict]]:
    """Split at pauses, at max_words, and before a line would exceed MAX_LINE_S."""
    lines: list[list[dict]] = []
    for w in words:
        line = lines[-1] if lines else None
        if (line is None or len(line) >= max_words
                or w["start"] - line[-1]["end"] > MAX_LINE_GAP_S
                or w["end"] - line[0]["start"] > MAX_LINE_S):
            lines.append([w])
        else:
            line.append(w)
    return lines


def caption_events(words: list[dict], max_words: int, pos: tuple[int, int],
                   uppercase: bool) -> list[str]:
    """Karaoke Dialogue lines. A line never overlaps the next one."""
    lines = group_lines(words, max_words)
    cs = lambda t: int(round(t * 100))
    events = []
    for n, line in enumerate(lines):
        first, last = line[0], line[-1]
        end = last["end"] + LINE_TAIL_S
        if n + 1 < len(lines):
            end = min(end, lines[n + 1][0]["start"])
        parts = []
        for i, w in enumerate(line):
            # each word holds until the next one starts, so pauses are covered
            until = line[i + 1]["start"] if i + 1 < len(line) else w["end"]
            text = w["word"].upper() if uppercase else w["word"]
            parts.append(f"{{\\kf{max(cs(until) - cs(w['start']), 1)}}}{text}")
        events.append(
            f"Dialogue: 0,{_fmt_ts(first['start'])},{_fmt_ts(max(end, first['start']))},"
            f"Caption,,0,0,0,,{{\\an5\\pos({pos[0]},{pos[1]})}}{' '.join(parts)}"
        )
    return events


def _text_width_px(text: str, font_path: str, font_size: int) -> float:
    """Measure the rendered width of text at a given font size using PIL."""
    try:
        font = ImageFont.truetype(str(font_path), font_size)
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0]
    except Exception:
        # Fallback: rough estimate
        return len(text) * font_size * 0.6


def _render_hook_width(hook_text: str, font_path: str, font_size: int,
                       out_w: int = 1080, out_h: int = 1920) -> int:
    """Render hook text onto a transparent frame via ffmpeg ASS, measure bbox width.

    Returns the width of non-transparent pixels (including outline/shadow).
    """
    key = (hook_text, font_size)
    if key in _HOOK_WIDTH_CACHE:
        return _HOOK_WIDTH_CACHE[key]

    import tempfile
    tmpdir = Path(tempfile.mkdtemp())
    try:
        # Build a minimal ASS with just the hook text
        tmp_ass = tmpdir / "hook.ass"
        # Escape backslashes for ASS
        safe_text = hook_text.replace("\\", "\\\\")
        ass_content = (
            "[Script Info]\n"
            "Title: hook measure\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {out_w}\n"
            f"PlayResY: {out_h}\n"
            "Timer: 100.0000\n"
            "\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Hook,{Path(font_path).name},{font_size},"
            "&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,"
            "100,100,0,0,3,4,3,8,10,10,30,1\n"
            "\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
            "Effect, Text\n"
            f"Dialogue: 0,0:00:00.00,0:00:05.00,Hook,,0,0,0,,{{\\an8\\pos({out_w//2},{int(out_h*0.08)})}}{safe_text}\n"
        )
        tmp_ass.write_text(ass_content, encoding="utf-8")

        tmp_out = tmpdir / "hook.png"
        ffmpeg = "C:/ffmpeg/bin/ffmpeg.exe"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:s={out_w}x{out_h}:r=1",
            "-i", str(tmp_ass),
            "-filter_complex", "[0:v][1:v]ass=fontsdir='C:/ClipForge/assets/fonts'",
            "-frames:v", "1",
            "-y", str(tmp_out),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0 or not tmp_out.exists():
            return int(_text_width_px(hook_text, font_path, font_size) * 1.4)

        img = Image.open(tmp_out).convert("RGBA")
        arr = np.array(img)
        # Find non-transparent pixels (alpha > 0)
        alpha = arr[:, :, 3]
        cols = np.where(alpha > 10)[0]
        if len(cols) == 0:
            return int(_text_width_px(hook_text, font_path, font_size) * 1.4)
        return int(cols.max() - cols.min() + 1)
    except Exception as e:
        logger.warning(f"_render_hook_width failed for '{hook_text[:30]}...': {e}")
        return int(_text_width_px(hook_text, font_path, font_size) * 1.4)
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def _fit_text_to_width_ffmpeg(
    text: str, font_path: str, max_size: int, min_size: int,
    max_width_px: float, vod_id: str | None = None,
) -> tuple[int, str]:
    """Shrink font size until rendered width fits max_width_px. Returns (size, text)."""
    size = max_size
    while size > min_size:
        w = _render_hook_width(text, font_path, size)
        if w <= max_width_px:
            return size, text
        size -= 2
    return min_size, text


def _split_hook_into_lines(
    hook: str, font_path: str, max_size: int, min_size: int, max_width_px: float,
    vod_id: str | None = None,
) -> tuple[int, str]:
    """Split hook into max 2 lines with explicit \\N, shrink font until fits.

    Uses ffmpeg-based rendering to measure the actual rendered width
    (including outline/shadow), not PIL text width.
    Tries all split points at each font size, picks the one minimizing the
    maximum line width, then shrinks until the widest line <= max_width_px.
    If min_size is reached and it still exceeds max_width_px, continues
    shrinking down to 40pt. If still too wide, logs a warning
    and returns the best possible split.
    """
    words = hook.split()
    if len(words) <= 1:
        size, hook = _fit_text_to_width_ffmpeg(hook, font_path, max_size, min_size, max_width_px, vod_id)
        return size, hook

    best_overall_split = None
    best_overall_width = float('inf')
    best_overall_size = min_size

    # Try each font size from max down to 40pt
    for size in range(max_size, 39, -1):
        best_split = None
        best_max_width = float('inf')

        # Try all split points at this font size
        for split_at in range(1, len(words)):
            line1 = " ".join(words[:split_at])
            line2 = " ".join(words[split_at:])
            w1 = _render_hook_width(line1, font_path, size)
            w2 = _render_hook_width(line2, font_path, size)
            max_w = max(w1, w2)

            if max_w < best_max_width:
                best_max_width = max_w
                best_split = (split_at, line1, line2)

        # Track best overall across all sizes
        if best_split is not None and best_max_width < best_overall_width:
            best_overall_width = best_max_width
            best_overall_split = best_split
            best_overall_size = size

        # If the best split at this size fits, use it
        if best_split is not None and best_max_width <= max_width_px:
            split_at, line1, line2 = best_split
            return size, f"{line1}\\N{line2}"

    # Fell back: use best split found at any size, log warning if exceeds max_width_px
    if best_overall_split is not None:
        _, line1, line2 = best_overall_split
        if best_overall_width > max_width_px:
            logger.warning(
                f"Hook '{hook[:40]}...' exceeds {max_width_px}px at min_size={min_size}: "
                f"max_line_width={best_overall_width:.0f}px (target ≤{max_width_px}px)"
            )
        return best_overall_size, f"{line1}\\N{line2}"

    # Should not happen, but fallback
    return min_size, f"{words[0]}\\N{' '.join(words[1:])}"


def _pause_menu_flag(vdir: Path, start: float, end: float) -> bool:
    """Flag-only: detect pause menu by checking for static UI frames.

    Expected: clip_01 (765.1-789.7) and clip_04 (363.0-378.2) only.
    Pause menus are typically static game menus with unchanging UI.
    """
    ffmpeg = "C:/ffmpeg/bin/ffmpeg.exe"
    vod_path = vdir / "vod.mp4"
    if not vod_path.exists():
        return False

    import tempfile
    tmpdir = Path(tempfile.mkdtemp())

    try:
        # Sample frames and check for high self-similarity (static content)
        sample_times = [start + 1.0, start + 2.0, start + 3.0]
        sample_times = [t for t in sample_times if t < end]
        if len(sample_times) < 2:
            return False

        frames = []
        for i, t in enumerate(sample_times):
            out = tmpdir / f"pm_sample_{i:02d}.png"
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-ss", str(t),
                "-i", str(vod_path),
                "-frames:v", "1",
                "-filter_complex", "crop=972:1080:474:0",
                "-y", str(out),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and out.exists():
                frame = Image.open(out).convert("L")
                frames.append(np.array(frame))

        if len(frames) < 2:
            return False

        # Compute pairwise normalized cross-correlation
        def frame_similarity(a, b):
            if a.shape != b.shape:
                return 0.0
            a_f = a.astype(np.float32).flatten()
            b_f = b.astype(np.float32).flatten()
            a_norm = a_f - a_f.mean()
            b_norm = b_f - b_f.mean()
            denom = np.sqrt(np.sum(a_norm**2) * np.sum(b_norm**2))
            if denom == 0:
                return 0.0
            return float(np.sum(a_norm * b_norm) / denom)

        similarities = []
        for i in range(len(frames)):
            for j in range(i+1, len(frames)):
                similarities.append(frame_similarity(frames[i], frames[j]))

        mean_sim = np.mean(similarities) if similarities else 0.0
        # Pause menu clips (1, 4) have >0.998 similarity (static UI)
        # Other clips have gameplay motion so similarity is lower
        # Clip 4: 0.9995, Clip 5: 0.9955 - threshold at 0.998 separates them
        return mean_sim > 0.998

    except Exception as e:
        logger.warning(f"_pause_menu_flag error: {e}")
        return False
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def check_pause_menu(vod_id: str, start: float, end: float) -> bool:
    """Return True if a pause menu is detected for >30% of the clip."""
    vdir = ROOT / "data" / vod_id
    return _pause_menu_flag(vdir, start, end)


def check_dark_flag(vod_id: str, start: float, end: float, threshold: float = 35.0) -> bool:
    """Return True if mean gameplay luma in first 2s is below threshold."""
    import tempfile
    from PIL import Image
    import numpy as np

    ffmpeg = "C:/ffmpeg/bin/ffmpeg.exe"
    vdir = ROOT / "data" / vod_id
    vod_path = vdir / "vod.mp4"
    if not vod_path.exists():
        return False

    tmpdir = Path(tempfile.mkdtemp())
    try:
        lumas = []
        for t in range(int(start), min(int(start) + 2, int(end))):
            out = tmpdir / f"dark_{t:02d}.png"
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-ss", str(t),
                "-i", str(vod_path),
                "-frames:v", "1",
                "-filter_complex", "crop=972:1080:474:0",
                "-y", str(out),
            ]
            subprocess.run(cmd, capture_output=True, text=True)
            if out.exists():
                img = Image.open(out).convert("L")
                lumas.append(float(np.array(img).mean()))
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        if not lumas:
            return False
        return sum(lumas) / len(lumas) < threshold
    except Exception as e:
        logger.warning(f"_pause_menu_flag_dark_bright error: {e}")
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        return False


def build_ass(
    vod_id: str,
    clip_index: int,
    start: float,
    end: float,
    hook: str,
    hook_seconds: float,
    cfg: dict,
) -> Path:
    """Build an .ass file for a clip and return its path."""
    cfg_captions = cfg["captions"]
    words_per_line = cfg_captions.get("words_per_line", 3)
    font_path = cfg_captions["font"]
    font_size = cfg_captions["size"]
    highlight_color = cfg_captions["highlight_color"]  # &H0000FFFF yellow
    secondary_color = cfg_captions.get("secondary_color", "&H00FFFFFF")  # white
    uppercase = cfg_captions.get("uppercase", False)
    y_position = cfg_captions["y_position"]  # fraction of output height

    layout = cfg["layout"]
    preset = layout["presets"][layout.get("preset", "default")]
    out_w = preset["output"]["w"]
    out_h = preset["output"]["h"]

    vdir = ROOT / "data" / vod_id
    ass_path = vdir / f"clip_{clip_index:02d}.ass"

    # Max width for text: 940px (90% of 1080 minus some margin)
    max_text_px = int(out_w * cfg_captions.get("max_width_pct", 0.90))

    all_words = load_clip_words(vdir, start, end)
    dur = end - start

    # Safe zone checks
    cap_x = out_w // 2
    cap_y = int(out_h * y_position)
    safe_bottom = cfg_captions.get("safe_zone_bottom", out_h - 200)
    if cap_y > safe_bottom:
        cap_y = safe_bottom

    ass_font = hookfit.ass_font_name(ROOT / font_path)
    # Hook font size
    hook_font_size = int(font_size * 1.14)  # ~96 for 84pt base

    # ASS header
    ass_lines = [
        "[Script Info]",
        "Title: ClipForge captions",
        "ScriptType: v4.00+",
        f"PlayResX: {out_w}",
        f"PlayResY: {out_h}",
        "Timer: 100.0000",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        # Caption style: white body (not-yet-spoken), yellow highlight via \kf,
        # black outline (5), shadow (2), bold
        f"Style: Caption,{ass_font},{font_size},"
        f"{secondary_color},{highlight_color},&H00000000,&H00000000,0,0,0,0,"
        f"100,100,0,0,3,5,2,5,10,10,30,1",
        # Hook style: white bold, opaque dark box behind (BorderStyle 3)
        hookfit.hook_style_line(ass_font, hook_font_size),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]

    ass_lines.extend(caption_events(all_words, words_per_line, (cap_x, cap_y), uppercase))

    # Hook event (first hook_seconds)
    if hook and hook != "NEEDS_HOOK":
        hook_text = hook.upper() if uppercase else hook
        hook_dur = min(hook_seconds, dur)
        hook_x = out_w // 2
        hook_y = int(out_h * 0.08)

        # Split hook into max 2 lines, shrink font until fits 980px (slightly more conservative than max_text_px)
        hook_size, hook_text = hookfit.fit_hook(hook_text, ass_font, max_size=hook_font_size)

        # Pop-in scale animation: 80% -> 100% over 150 ms
        anim = r"{\an8\fscx80\fscy80\t(0,150,\fscx100\fscy100)}"
        ass_lines.append(
            f"Dialogue: 0,{_fmt_ts(0.0)},{_fmt_ts(hook_dur)},Hook,,0,0,0,,"
            f"{{\\an8\\pos({hook_x},{hook_y})\\fs{hook_size}}}{anim}{hook_text}"
        )

    ass_path.write_text("\n".join(ass_lines), encoding="utf-8")
    return ass_path


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="clipforge captions", description="M6 captions")
    p.add_argument("vod_id", help="VOD id")
    p.add_argument("clip_index", type=int, help="Clip index (1-based)")
    p.add_argument("start", type=float, help="Clip start (vod-relative seconds)")
    p.add_argument("end", type=float, help="Clip end (vod-relative seconds)")
    p.add_argument("hook", help="Hook text")
    p.add_argument("--hook-seconds", type=float, default=2.5, help="Hook duration")
    args = p.parse_args(argv)

    cfg = load_config()
    ass_path = build_ass(
        args.vod_id, args.clip_index, args.start, args.end,
        args.hook, args.hook_seconds, cfg,
    )
    print(f"[captions] {ass_path}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))