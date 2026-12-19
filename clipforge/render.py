"""M5/M6/M7: Layout render with captions, zooms, and SFX.

One ffmpeg filter_complex per clip:
  - crop the facecam box, scale to 1080xfacecam_height (crop to fill, keep aspect)
  - crop the gameplay box, scale to fill the remaining height (crop to fill, keep aspect)
  - vstack them into 1080x1920
  - light unsharp + eq on facecam; eq on gameplay
  - burn in .ass subtitles (captions + hook) with fontsdir pointing at assets/fonts
  - encode h264_nvenc, 1080x1920, 30fps, yuv420p, +faststart

M7 additions:
  - Zooms: find audio peaks (>=4s apart, max 3 per 30s). Apply time-based crop
    expression to gameplay layer only: ease 1.0->1.15 over 0.25s, hold 0.6s,
    ease back. Punch-in on facecam layer (1.0->1.2) for the single loudest peak.
    No zoompan.
  - SFX: whoosh at clip start, hit on loudest peak, keyword ding (max 2).
    Mix with adelay+amix, limit each SFX to max_per_clip.
  - --no-fx flag for A/B comparisons.

Also exports stills at each zoom peak (marked timestamps) to output/<vod_id>/stills/.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import wave
import struct
import tempfile
from pathlib import Path

import numpy as np

from .util import load_config, setup_logging, ROOT, ffmpeg_path, ffprobe_path
from .captions import check_pause_menu, check_dark_flag
from .facecam import check_no_facecam


def _seconds(bitrate: str) -> str:
    """Return bufsize as 2x bitrate with same suffix."""
    num = float(bitrate.rstrip("KMGk"))
    suffix = bitrate[-1]
    return f"{int(num * 2)}{suffix}"


def _escape_ass_path(path: Path) -> str:
    """Escape a Windows path for ffmpeg subtitles= filter (forward slashes, escaped colons)."""
    return str(path).replace("\\", "/").replace(":", "\\:")


def _extract_audio_segment(vod_path: Path, start: float, end: float,
                           tmpdir: Path) -> Path:
    """Extract audio from vod.mp4 section [start, end) as 16kHz mono WAV."""
    wav_path = tmpdir / f"audio_{start:.0f}_{end:.0f}.wav"
    cmd = [
        ffmpeg_path(load_config()),
        "-hide_banner", "-loglevel", "error",
        "-ss", str(start),
        "-i", str(vod_path),
        "-t", str(end - start),
        "-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
        "-y", str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    return wav_path


def _find_audio_peaks(wav_path: Path, min_gap_s: float = 4.0,
                      max_peaks: int = 3) -> list[tuple[float, float]]:
    """Find audio peaks in a WAV file.

    Returns list of (time_s, amplitude) tuples, sorted by time.
    At most max_peaks peaks, separated by at least min_gap_s.
    """
    try:
        with wave.open(str(wav_path), "rb") as w:
            n_channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            framerate = w.getframerate()
            n_frames = w.getnframes()
            raw = w.readframes(n_frames)

        if sampwidth == 2:
            samples = np.array(struct.unpack(f"<{n_frames * n_channels}h", raw),
                               dtype=np.float64) / 32768.0
        elif sampwidth == 1:
            samples = np.array(struct.unpack(f"{n_frames * n_channels}B", raw),
                               dtype=np.float64)
            samples = (samples - 128) / 128.0
        else:
            return []

        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)

        # Compute RMS in 50ms windows
        win_size = int(framerate * 0.05)
        n_windows = len(samples) // win_size
        rms = np.sqrt(np.mean(samples[:n_windows * win_size]
                              .reshape(n_windows, win_size) ** 2, axis=1))
        times = np.arange(n_windows) * win_size / framerate

        # Find peaks (local maxima)
        peaks = []
        for i in range(1, n_windows - 1):
            if rms[i] > rms[i - 1] and rms[i] >= rms[i + 1]:
                peaks.append((times[i], rms[i]))

        # Sort by amplitude descending
        peaks.sort(key=lambda x: x[1], reverse=True)

        # Select top peaks with min_gap_s separation
        selected = []
        for t, amp in peaks:
            if all(abs(t - pt) >= min_gap_s for pt, _ in selected):
                selected.append((t, amp))
            if len(selected) >= max_peaks:
                break

        # Sort by time
        selected.sort(key=lambda x: x[0])
        return selected
    except Exception:
        return []


def _render_hook_width(hook_text: str, font_path: str, font_size: int,
                       out_w: int = 1080, out_h: int = 1920) -> int:
    """Render hook text onto a transparent frame via ffmpeg ASS, measure bbox width.

    Returns the width of non-transparent pixels (including outline/shadow).
    """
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
            f"Dialogue: 0,0:00:00.00,0:00:05.00,Hook,,0,0,0,{{\\an8\\pos({out_w//2},{int(out_h*0.08)})}}{safe_text}\n"
        )
        tmp_ass.write_text(ass_content, encoding="utf-8")

        tmp_out = tmpdir / "hook.png"
        ffmpeg = ffmpeg_path(load_config())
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
    except Exception:
        return int(_text_width_px(hook_text, font_path, font_size) * 1.4)
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def _text_width_px(text: str, font_path: str, font_size: int) -> float:
    """Measure the rendered width of text at a given font size using PIL."""
    try:
        font = ImageFont.truetype(str(font_path), font_size)
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0]
    except Exception:
        # Fallback: rough estimate
        return len(text) * font_size * 0.6


def _fit_text_to_width(text: str, font_path: str, max_size: int,
                       min_size: int, max_width_px: float) -> tuple[int, str]:
    """Shrink font size until text fits within max_width_px."""
    size = max_size
    while size > min_size:
        w = _text_width_px(text, font_path, size)
        if w <= max_width_px:
            return size, text
        size -= 2
    return min_size, text


def _split_hook_into_lines(
    hook: str, font_path: str, max_size: int, min_size: int, max_width_px: float,
    vod_id: str | None = None,
) -> tuple[int, str]:
    """Split hook into max 2 lines with explicit \\N, shrink font until fits."""
    words = hook.split()
    if len(words) <= 1:
        size, hook = _fit_text_to_width_ffmpeg(hook, font_path, max_size, min_size, max_width_px, vod_id)
        return size, hook

    # Try splitting at each word boundary
    best = None
    for split_at in range(1, len(words)):
        line1 = " ".join(words[:split_at])
        line2 = " ".join(words[split_at:])
        w1 = _render_hook_width(line1, font_path, max_size)
        w2 = _render_hook_width(line2, font_path, max_size)
        widest = max(w1, w2)
        if widest <= max_width_px:
            size = max_size
            best = (size, f"{line1}\\N{line2}")
            break

    if best is None:
        # Even split doesn't fit; shrink font and try again
        for size in range(max_size, min_size - 1, -2):
            for split_at in range(1, len(words)):
                line1 = " ".join(words[:split_at])
                line2 = " ".join(words[split_at:])
                w1 = _render_hook_width(line1, font_path, size)
                w2 = _render_hook_width(line2, font_path, size)
                if max(w1, w2) <= max_width_px:
                    return size, f"{line1}\\N{line2}"
        # Last resort: shrink to min_size
        return min_size, f"{words[0]}\\N{' '.join(words[1:])}"

    return best


def _build_zoom_filter(times: list[float], max_zoom: float = 1.18,
                       ease_s: float = 0.25, hold_s: float = 0.6) -> str | None:
    """Build an ffmpeg zoom factor expression for zoom effects.

    Returns the zoom factor expression z(t) that can be used in a crop expression
    as: crop=iw/z:ih/z:(iw-iw/z)*0.5:(ih-ih/z)*0.5

    For each peak at time t:
      - ease from 1.0 to max_zoom over ease_s seconds
      - hold at max_zoom for hold_s seconds
      - ease back from max_zoom to 1.0 over ease_s seconds
    """
    if not times:
        return None

    # Build a zoom factor expression per peak.
    # Shape: ramps up over ease_s, holds max_zoom for hold_s, ramps back down.
    # Uses min/max on clamped ramps so no nested-if parens are needed inside the
    # crop expression (ffmpeg's crop field parser is strict about parens).
    zoom_exprs = []
    for peak_t in times:
        t0 = peak_t
        t2 = peak_t + ease_s + hold_s
        # up   = 1 + (max_zoom-1) * clamp((t-t0)/ease_s, 0, 1)
        # down = max_zoom - (max_zoom-1) * clamp((t-t2)/ease_s, 0, 1)
        up = f"1+({max_zoom}-1)*min(max(t-{t0},0),{ease_s})/{ease_s}"
        down = f"{max_zoom}-({max_zoom}-1)*min(max(t-{t2},0),{ease_s})/{ease_s}"
        # take the smaller of up and down -> the ramp shape
        z = f"min({up},{down})"
        zoom_exprs.append(z)

    if len(zoom_exprs) == 1:
        z = zoom_exprs[0]
    else:
        # ffmpeg max/min are binary; nest them: max(a,b,c) -> max(a,max(b,c))
        z = zoom_exprs[0]
        for expr in zoom_exprs[1:]:
            z = f"max({z},{expr})"

    # Escape commas for ffmpeg filtergraph
    return z.replace(",", "\\,")


def _filter_zoom_peaks(peaks: list[tuple[float, float]], wav_path: Path,
                       threshold_db: float = 6.0) -> list[float]:
    """Filter peaks to those >= threshold_db above clip's median short-term RMS.

    Returns list of peak times that pass the threshold, separated by >= 4s.
    If none qualify, falls back to single loudest peak if >= 4 dB above median.
    """
    if not peaks:
        return []

    try:
        with wave.open(str(wav_path), "rb") as w:
            n_channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            framerate = w.getframerate()
            n_frames = w.getnframes()
            raw = w.readframes(n_frames)

        if sampwidth == 2:
            samples = np.array(struct.unpack(f"<{n_frames * n_channels}h", raw),
                               dtype=np.float64) / 32768.0
        elif sampwidth == 1:
            samples = np.array(struct.unpack(f"{n_frames * n_channels}B", raw),
                               dtype=np.float64)
            samples = (samples - 128) / 128.0
        else:
            return []

        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)

        # Compute RMS in 50ms windows (same as _find_audio_peaks)
        win_size = int(framerate * 0.05)
        n_windows = len(samples) // win_size
        rms = np.sqrt(np.mean(samples[:n_windows * win_size]
                              .reshape(n_windows, win_size) ** 2, axis=1))

        median_rms = np.median(rms)
        if median_rms <= 0:
            return []

        median_db = 20 * np.log10(median_rms)

        # Filter peaks: only those >= threshold_db above median
        filtered = []
        for t, amp in peaks:
            peak_db = 20 * np.log10(max(amp, 1e-10))
            if peak_db >= median_db + threshold_db:
                filtered.append(t)

        # Separate by >= 4s
        filtered.sort()
        separated = []
        for t in filtered:
            if not separated or t - separated[-1] >= 4.0:
                separated.append(t)
        filtered = separated[:3]  # max 3

        if filtered:
            return filtered

        # Fallback: loudest peak if >= 4 dB above median
        loudest = max(peaks, key=lambda x: x[1])
        loudest_db = 20 * np.log10(max(loudest[1], 1e-10))
        if loudest_db >= median_db + 4.0:
            return [loudest[0]]

        return []

    except Exception:
        return []


def _rule_trigger(rule: dict) -> str:
    """Return the rule's trigger name.

    YAML parses an unquoted ``on:`` key as the boolean True, so the trigger may
    arrive under either the string key "on" or the boolean key True.
    """
    trigger = rule.get("on", rule.get(True))
    return trigger if isinstance(trigger, str) else ""


def _build_sfx_filter(vod_path: Path, start: float, end: float, tmpdir: Path,
                      cfg: dict) -> tuple[list[Path], str, list[dict]]:
    """Build the SFX mix for a clip.

    Returns (sfx_input_paths, filtergraph_fragment, sfx_events).
    The filtergraph fragment mixes the source audio ([0:a]) with each SFX input
    ([1:a], [2:a], ...) and labels the result [a].

    The filter chain chains adelay+volume directly into amix inputs so that
    amix receives the processed filter outputs as its inputs.
    """
    sfx_cfg = cfg.get("sfx", {})
    rules = sfx_cfg.get("rules", [])

    # Extract clip audio
    wav_path = _extract_audio_segment(vod_path, start, end, tmpdir)

    # Find audio peaks for hit placement
    peaks = _find_audio_peaks(wav_path, min_gap_s=4.0, max_peaks=3)

    sfx_events = []

    # clip_start: whoosh
    for rule in rules:
        if _rule_trigger(rule) == "clip_start":
            sfx_events.append({
                "time": 0.0,
                "file": rule["file"],
                "gain_db": rule.get("gain_db", -6),
                "trigger": "clip_start",
            })

    # loudest_peak: hit
    for rule in rules:
        if _rule_trigger(rule) == "loudest_peak" and peaks:
            loudest = max(peaks, key=lambda x: x[1])
            sfx_events.append({
                "time": loudest[0],
                "file": rule["file"],
                "gain_db": rule.get("gain_db", -4),
                "trigger": "loudest_peak",
                "peak_time": loudest[0],
                "peak_amp": loudest[1],
            })

    # keyword: ding - only on actual word matches in transcript
    for rule in rules:
        if _rule_trigger(rule) == "keyword":
            words = rule.get("words", [])
            max_per_clip = rule.get("max_per_clip", 2)
            # Load transcript words for this clip
            vdir = Path(str(vod_path).replace("vod.mp4", ""))
            transcript_words = []
            for tfile in sorted(vdir.glob("transcript_*.json")):
                td = json.loads(tfile.read_text(encoding="utf-8"))
                for w in td["words"]:
                    if start <= w["start"] < end:
                        transcript_words.append({
                            "word": w["word"].strip().lower(),
                            "time": w["start"] - start,
                        })

            ding_count = 0
            for tw in transcript_words:
                if ding_count >= max_per_clip:
                    break
                for kw in words:
                    if kw.lower() in tw["word"]:
                        sfx_events.append({
                            "time": tw["time"],
                            "file": rule["file"],
                            "gain_db": rule.get("gain_db", -8),
                            "trigger": "keyword",
                            "matched_word": kw,
                        })
                        ding_count += 1
                        break

    sfx_events.sort(key=lambda x: x["time"])

    if not sfx_events:
        return [], "", []

    sfx_dir = ROOT / "assets" / "sfx"
    input_paths: list[Path] = []
    graph_parts: list[str] = []
    sfx_labels: list[str] = []

    for i, event in enumerate(sfx_events):
        sfx_path = sfx_dir / event["file"]
        if not sfx_path.exists():
            continue

        # SFX files become inputs 1..N (input 0 is the VOD)
        input_paths.append(sfx_path)
        sfx_idx = len(input_paths)
        delay_ms = int(event["time"] * 1000)
        gain_db = event.get("gain_db", -6)
        gain_factor = 10 ** (gain_db / 20.0)

        # Chain adelay+volume into a labelled output for amix
        graph_parts.append(
            f"[{sfx_idx}:a]adelay={delay_ms}|{delay_ms},"
            f"volume={gain_factor}[sfx{sfx_idx}]"
        )
        sfx_labels.append(f"[sfx{sfx_idx}]")

    if not sfx_labels:
        return [], "", sfx_events

    # amix takes: base audio [0:a] + each sfx filter output
    # The inputs must be chained directly in the amix specification
    sfx_in = "".join(sfx_labels)
    graph_parts.append(
        f"[0:a]{sfx_in}amix=inputs={len(sfx_labels) + 1}"
        f":duration=longest:normalize=0[a]"
    )

    return input_paths, ";".join(graph_parts), sfx_events


def run(vod_id: str) -> int:
    cfg = load_config()
    logger = setup_logging("render")
    layout = cfg["layout"]
    render_cfg = cfg["render"]
    captions_cfg = cfg["captions"]

    vdir = ROOT / "data" / vod_id
    selected_path = vdir / "selected.json"
    if not selected_path.exists():
        print(f"[render] ERROR: {selected_path} not found. Run select first.")
        return 1

    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    clips = selected["selected"]
    section_start = selected.get("section_start", 0.0)
    section_end = selected.get("section_end", 0.0)

    outdir = ROOT / "output" / vod_id
    outdir.mkdir(parents=True, exist_ok=True)
    stills_dir = outdir / "stills"
    stills_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = ffmpeg_path(cfg)
    scratch = Path(tempfile.mkdtemp(prefix="render_"))  # clip audio for peak detection

    preset_name = layout.get("preset", "default")
    preset = layout["presets"][preset_name]
    facecam = preset["facecam"]
    gameplay = preset["gameplay"]
    output = preset["output"]
    facecam_height = preset["facecam_height"]
    facecam_eq = preset.get("facecam_eq", "")
    gameplay_eq = preset.get("gameplay_eq", "")

    ow = output["w"]
    oh = output["h"]
    fps = output["fps"]
    gh = oh - facecam_height

    encoder = render_cfg["encoder"]
    bitrate = render_cfg["bitrate"]
    loudness = render_cfg["loudness_lufs"]
    hook_seconds_val = float(render_cfg.get("hook_seconds", 2.5))

    vod_path = vdir / "vod.mp4"
    assets_fonts = ROOT / "assets" / "fonts"

    flag_results: dict[int, dict[str, bool]] = {}
    zoom_events_all: dict[int, list[dict]] = {}
    sfx_events_all: dict[int, list[dict]] = {}

    for i, clip in enumerate(clips, 1):
        start = float(clip["start"])
        end = float(clip["end"])
        dur = end - start

        out_path = outdir / f"clip_{i:02d}.mp4"

        # Build captions .ass file
        ass_path = vdir / f"clip_{i:02d}.ass"
        from .captions import build_ass
        ass_path = build_ass(
            vod_id, i, start, end, clip.get("hook", ""), hook_seconds_val, cfg,
        )

        # Pause-menu and DARK flags
        pm_flag = check_pause_menu(vod_id, start, end)
        dark_flag = check_dark_flag(vod_id, start, end)
        nf_flag = check_no_facecam(vod_path, start, end, cfg)
        flag_results[i] = {"pause_menu": pm_flag, "dark": dark_flag, "no_facecam": nf_flag}
        if nf_flag:
            print(f"[render] clip {i}: [NO_FACECAM] flag")

        if pm_flag:
            print(f"[render] clip {i}: [PAUSE_MENU] flag")
        if dark_flag:
            print(f"[render] clip {i}: [DARK] flag")

        # M7: Find audio peaks for zoom placement
        extract_wav = _extract_audio_segment(vod_path, start, end, scratch)
        peaks = _find_audio_peaks(extract_wav, min_gap_s=4.0, max_peaks=3)

        # Filter zoom peaks: only those ≥ 6 dB above clip's median RMS
        zoom_times = _filter_zoom_peaks(peaks, extract_wav, threshold_db=6.0)

        # Build zoom expressions (returns zoom factor z)
        gameplay_zoom_factor = _build_zoom_filter(zoom_times)

        # Facecam punch-in on loudest peak (from filtered peaks)
        facecam_zoom_times = []
        if zoom_times:
            # Find the loudest peak from the filtered list
            loudest_peak = max((p for p in peaks if p[0] in zoom_times), key=lambda x: x[1])
            facecam_zoom_times = [loudest_peak[0]]

        facecam_zoom_factor = _build_zoom_filter(facecam_zoom_times, max_zoom=1.2)

        # Facecam: crop source box, scale to fill ow x facecam_height, crop to exact
        fc = (
            f"crop={facecam['w']}:{facecam['h']}:{facecam['x']}:{facecam['y']},"
            f"scale={ow}:{facecam_height}:force_original_aspect_ratio=increase,"
            f"crop={ow}:{facecam_height}"
        )
        if facecam_eq:
            fc += f",eq={facecam_eq}"
        fc += f",unsharp=5:5:0.8:5:5:0.0"

        # Gameplay: crop source box, scale to fill ow x gh, crop to exact
        gp = (
            f"crop={gameplay['w']}:{gameplay['h']}:{gameplay['x']}:{gameplay['y']},"
            f"scale={ow}:{gh}:force_original_aspect_ratio=increase,"
            f"crop={ow}:{gh}"
        )
        if gameplay_eq:
            gp += f",eq={gameplay_eq}"

        # Apply zooms: use scale with eval_mode=frame and separate w/h expressions
        # This keeps output dimensions fixed for vstack while allowing time-varying zoom
        # Wrap expressions in single quotes so ffmpeg keeps escaped commas
        if facecam_zoom_factor:
            z = facecam_zoom_factor
            fc_zoom = fc + f",scale=w='{ow}*{z}':h='{facecam_height}*{z}':eval=frame,crop={ow}:{facecam_height}"
        else:
            fc_zoom = fc

        if gameplay_zoom_factor:
            z = gameplay_zoom_factor
            gp_zoom = gp + f",scale=w='{ow}*{z}':h='{gh}*{z}':eval=frame,crop={ow}:{gh}"
        else:
            gp_zoom = gp

        # Subtitles filter
        ass_escaped = _escape_ass_path(ass_path)
        fontsdir_escaped = _escape_ass_path(assets_fonts)
        sub_filter = f"subtitles='{ass_escaped}':fontsdir='{fontsdir_escaped}'"

        vf = (
            f"[0:v]{fc_zoom}[fc];[0:v]{gp_zoom}[gp];"
            f"[fc][gp]vstack=inputs=2[v];"
            f"[v]{sub_filter}[v]"
        )

        # M7: SFX mixing
        sfx_inputs, sfx_graph, sfx_events = _build_sfx_filter(
            vod_path, start, end, scratch, cfg
        )
        sfx_events_all[i] = sfx_events

        # Render video + audio (amix with normalize=0, no loudnorm yet)
        # We'll fix loudness in a separate step
        combined_graph = f"{vf};{sfx_graph}" if sfx_graph else vf

        t0 = time.time()
        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error",
            "-ss", str(start),
            "-i", str(vod_path),
        ]
        for sfx_path in sfx_inputs:
            cmd += ["-i", str(sfx_path)]
        cmd += [
            "-t", str(dur),
            "-filter_complex", combined_graph,
            "-map", "[v]",
            "-map", "[a]" if sfx_graph else "0:a?",
            "-c:v", encoder,
            "-preset", "p4",
            "-b:v", bitrate,
            "-maxrate", bitrate,
            "-bufsize", _seconds(bitrate),
            "-r", str(fps),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            "-y", str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        render_time = time.time() - t0

        if result.returncode != 0:
            print(f"[render] clip {i}: FAILED")
            print(result.stderr[-1500:])
            return 1

        # Export stills at each zoom peak (filtered)
        for j, peak_t in enumerate(zoom_times):
            still_t = min(peak_t, dur * 0.9)
            still_path = stills_dir / f"clip_{i:02d}_zoom{j+1}.png"
            cmd_still = [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-ss", str(still_t),
                "-i", str(out_path),
                "-frames:v", "1",
                "-y", str(still_path),
            ]
            subprocess.run(cmd_still, check=True)

        # Also export still at 1.0s
        still_t = min(1.0, dur * 0.5)
        still_path = stills_dir / f"clip_{i:02d}_still1.png"
        cmd_still = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error",
            "-ss", str(still_t),
            "-i", str(out_path),
            "-frames:v", "1",
            "-y", str(still_path),
        ]
        subprocess.run(cmd_still, check=True)

        print(f"[render] clip {i}: {start:.1f}-{end:.1f}s ({dur:.1f}s) "
              f"render_time={render_time:.1f}s -> {out_path.name} "
              f"zooms={len(zoom_times)} sfx={len(sfx_events)} "
              f"stills -> {stills_dir.name}")

        # Attach flags to the clip dict for selected.json
        flags = flag_results.get(i, {})
        clip["pause_menu"] = bool(flags.get("pause_menu"))
        clip["dark"] = bool(flags.get("dark"))
        clip["no_facecam"] = bool(flags.get("no_facecam"))
        clip["zoom_events"] = [{"time": round(t, 2), "zoom": 1.18} for t in zoom_times]
        clip["sfx_events"] = [{"time": round(e["time"], 2), "file": e["file"],
                               "trigger": e["trigger"], "gain_db": e.get("gain_db", 0)}
                              for e in sfx_events]

    # Final audio step on the delivered files (-14 LUFS, TP <= -1 dBTP)
    from .finalize import finalize_clip
    print("[render] finalizing loudness...")
    for i in range(1, len(clips) + 1):
        fi, ftp = finalize_clip(outdir / f"clip_{i:02d}.mp4")
        print(f"[render] clip {i}: I={fi:.2f} LUFS, TP={ftp:.2f} dBTP")

    (vdir / "selected.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )

    # Regenerate selected.md with flag info
    md_lines = [f"# Selected clips — {vod_id}",
                f"Section: {section_start:.0f}s - {section_end:.0f}s",
                f"Candidates: {len(clips)}, kept: {len(clips)}",
                ""]
    for i, c in enumerate(clips, 1):
        flags = []
        if c.get("pause_menu"):
            flags.append("[PAUSE_MENU]")
        if c.get("dark"):
            flags.append("[DARK]")
        if c.get("no_facecam"):
            flags.append("[NO_FACECAM]")
        flag_str = f"  {' | '.join(flags)}" if flags else ""
        md_lines.append(f"## Clip {i}: {c['start']:.1f}s - {c['end']:.1f}s "
                        f"({c['end']-c['start']:.1f}s){flag_str}")
        md_lines.append(f"- **Hook:** {c['hook']}")
        md_lines.append(f"- **Title:** {c['title']}")
        md_lines.append(f"- **Reason:** {c['reason']}")
        md_lines.append(f"- **Quality:** {c['clip_quality']}/10  "
                        f"**Candidate score:** {c['candidate_score']:.2f}")
        if c.get("zoom_events"):
            zoom_times = [f"{e['time']:.2f}s" for e in c["zoom_events"]]
            md_lines.append(f"- **Zooms:** {', '.join(zoom_times)}")
        if c.get("sfx_events"):
            sfx_desc = [f"{e['trigger']}({e['file']})@{e['time']:.2f}s"
                        for e in c["sfx_events"]]
            md_lines.append(f"- **SFX:** {', '.join(sfx_desc)}")
        if c.get("first_sentence"):
            md_lines.append(f"- **Starts with:** {c['first_sentence']}")
        if c.get("last_sentence"):
            md_lines.append(f"- **Ends with:** {c['last_sentence']}")
        md_lines.append("")

    (vdir / "selected.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[render] done: {len(clips)} clips -> {outdir}")
    print(f"[render] stills -> {stills_dir}")
    return 0


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="clipforge render",
                                description="M5/M6/M7 layout render with captions, zooms, and SFX")
    p.add_argument("vod_id", help="VOD id to render clips for")
    args = p.parse_args(argv)
    return run(args.vod_id)


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))