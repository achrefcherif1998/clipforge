"""M2: Moment scoring.

Reads data/<vod_id>/vod.mp4 audio (16 kHz), chat.json and viewer_clips.json,
computes four signals per window (window_s/step_s):
  chat_rate    - messages per second
  emotes       - count of configured emotes (blended 50/50 with per-message rate)
  audio        - RMS loudness (0 in muted/digital-silence ranges)
  viewer_clips - count of viewer clips overlapping window, weighted by log(view_count)

Robust z-score normalizes each signal over the whole VOD (clamped to [-3, +5]),
weighted sum with config weights, chat signal shifted earlier (chat reacts after
the moment). Windows overlapping muted ranges are marked `unusable` and excluded
from candidates. Only candidates with score > min_score are kept.

Writes signals.csv and candidates.json (start, end, score, per-signal breakdown,
usable flag). Supports --shift for chat time-shift and --plot to save a PNG.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .util import load_config, setup_logging, ROOT, ffmpeg_path, ffprobe_path

SECTION_START = None  # set per run from manifest (VOD-absolute seconds)


def _section_relative(seconds: float) -> float:
    if SECTION_START is None:
        return seconds
    return seconds - SECTION_START


def load_manifest(vod_id: str) -> dict:
    vdir = ROOT / "data" / vod_id
    return json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))


def extract_audio(vod_id: str, out_wav: Path, sr: int = 16000) -> None:
    cfg = load_config()
    ffmpeg = ffmpeg_path(cfg)
    vdir = ROOT / "data" / vod_id
    vod_path = vdir / "vod.mp4"
    tmp = out_wav.with_name(out_wav.stem + ".tmp.wav")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(vod_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16",
        "-y", str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(out_wav)  # never leave a half-written wav behind


def _muted_ranges(manifest: dict) -> list:
    """List of (start, end) muted ranges in section-relative seconds."""
    out = []
    sec_start = manifest["section_start"]
    sec_dur = manifest["section_duration"]
    for seg in manifest.get("muted_segments", []):
        s = _section_relative(seg["offset"])
        e = _section_relative(seg["offset"] + seg["duration"])
        if e > 0 and s < sec_dur:
            out.append((max(0.0, s), min(e, sec_dur)))
    return out


def compute_signals(vod_id: str, cfg: dict, shift_s: float = 8.0):
    scoring = cfg["scoring"]
    window_s = scoring["window_s"]
    step_s = scoring["step_s"]
    weights = scoring["weights"]
    emotes = scoring["emotes"]
    min_gap_s = scoring["min_gap_s"]
    top_n = scoring["top_n"]
    min_score = scoring.get("min_score", 0.5)

    vdir = ROOT / "data" / vod_id
    manifest = load_manifest(vod_id)
    global SECTION_START
    SECTION_START = manifest["section_start"]
    dur = manifest["section_duration"]

    wav_path = vdir / "audio16k.wav"
    if not wav_path.exists():
        extract_audio(vod_id, wav_path)

    audio, sr = sf.read(str(wav_path), always_2d=False, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # --- muted ranges (section-relative) ---
    muted = _muted_ranges(manifest)

    # --- digital silence detection (< -60 dBFS for > 3s) ---
    hop = int(0.5 * sr)
    silence_ranges = []
    if len(audio) > 0:
        rms_db = []
        times = []
        for t0 in range(0, len(audio), hop):
            seg = audio[t0:t0 + hop]
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)
            rms_db.append(20 * math.log10(rms))
            times.append(t0 / sr)
        rms_db = np.array(rms_db)
        times = np.array(times)
        silent = rms_db < -60.0
        in_run = False
        run_start = 0.0
        for t, s in zip(times, silent):
            if s and not in_run:
                in_run = True
                run_start = t
            elif not s and in_run:
                in_run = False
                if t - run_start > 3.0:
                    silence_ranges.append((run_start, t))
        if in_run and times[-1] - run_start > 3.0:
            silence_ranges.append((run_start, float(times[-1])))
    muted.extend(silence_ranges)

    # --- chat ---
    chat_path = vdir / "chat.json"
    chat = json.loads(chat_path.read_text(encoding="utf-8"))
    comments = chat.get("comments", [])
    chat_times = []
    emote_set = set(e.lower() for e in emotes)
    for c in comments:
        off = c.get("content_offset_seconds")
        if off is None:
            continue
        t_rel = _section_relative(off)
        if 0 <= t_rel <= dur:
            chat_times.append(t_rel)
    chat_times = np.array(sorted(chat_times))

    # --- viewer clips (section-relative) ---
    clips = json.loads((vdir / "viewer_clips.json").read_text(encoding="utf-8"))
    clip_times = []
    clip_weights = []
    for c in clips:
        off = c.get("vod_offset")
        if off is None:
            continue
        t_rel = _section_relative(off)
        if 0 <= t_rel <= dur:
            clip_times.append(t_rel)
            clip_weights.append(math.log1p(c.get("view_count", 1)))
    clip_pairs = sorted(zip(clip_times, clip_weights), key=lambda p: p[0])
    clip_times = np.array([p[0] for p in clip_pairs])
    clip_weights = np.array([p[1] for p in clip_pairs])

    # --- window grid ---
    n_windows = (
        max(1, math.ceil((dur - window_s) / step_s) + 1) if dur > window_s else 1
    )
    starts = np.arange(n_windows) * step_s
    ends = np.minimum(starts + window_s, dur)

    def _window_usable(s, e):
        for ms, me in muted:
            if s < me and e > ms:
                return False
        return True

    usable = np.array([_window_usable(s, e) for s, e in zip(starts, ends)])

    # --- signal arrays ---
    chat_rate = np.zeros(n_windows)
    audio_rms = np.zeros(n_windows)
    clip_counts = np.zeros(n_windows)

    # chat rate (shifted earlier by shift_s)
    shifted = chat_times - shift_s
    shifted = shifted[(shifted >= 0) & (shifted <= dur)]
    for i in range(n_windows):
        s, e = starts[i], ends[i]
        chat_rate[i] = np.count_nonzero((shifted >= s) & (shifted < e)) / window_s

    # emotes per window + per-message rate
    msgs = []
    for c in comments:
        off = c.get("content_offset_seconds")
        if off is None:
            continue
        body = c.get("message", {}).get("body", "")
        toks = [tok.lower().strip(".,!?") for tok in body.split()]
        msgs.append((_section_relative(off), sum(1 for tok in toks if tok in emote_set)))
    msgs.sort()
    msg_times = np.array([m[0] for m in msgs])
    cum = np.concatenate([[0], np.cumsum([m[1] for m in msgs])])
    lo = np.searchsorted(msg_times, starts, side="left")
    hi = np.searchsorted(msg_times, ends, side="left")
    emote_raw = (cum[hi] - cum[lo]).astype(float)
    emote_per_msg = emote_raw / np.maximum(hi - lo, 1)

    # audio RMS per window (0 in muted ranges)
    for i in range(n_windows):
        s, e = starts[i], ends[i]
        if not usable[i]:
            audio_rms[i] = 0.0
            continue
        seg = audio[int(s * sr):int(e * sr)]
        if len(seg):
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)
            audio_rms[i] = 20 * math.log10(rms)

    # viewer clips per window (weighted)
    if len(clip_times) > 0:
        order = np.argsort(clip_times)
        ct = clip_times[order]
        cw = clip_weights[order]
        for i in range(n_windows):
            s, e = starts[i], ends[i]
            m = (ct >= s) & (ct < e)
            clip_counts[i] = cw[m].sum()

    # --- robust z-score with clamping [-3, +5] ---
    def robust_z(x):
        med = np.median(x)
        mad = np.median(np.abs(x - med)) + 1e-9
        z = (x - med) / (1.4826 * mad)
        return np.clip(z, -3.0, 5.0)

    z_chat = robust_z(chat_rate)
    emote_blended = 0.5 * emote_raw + 0.5 * emote_per_msg * max(
        1.0, float(np.median(emote_raw)) or 1.0
    )
    z_emote = robust_z(emote_blended)
    z_audio = robust_z(audio_rms)
    z_clip = robust_z(clip_counts)

    # --- weighted score ---
    w = weights
    score = (
        w.get("chat_rate", 0) * z_chat
        + w.get("emotes", 0) * z_emote
        + w.get("audio", 0) * z_audio
        + w.get("viewer_clips", 0) * z_clip
    )

    # --- peak picking: top N usable windows at least min_gap_s apart, score > min_score ---
    order = np.argsort(-score)
    picked = []
    for idx in order:
        if not usable[idx]:
            continue
        if score[idx] <= min_score:
            continue
        if all(abs(starts[idx] - starts[p]) >= min_gap_s for p in picked):
            picked.append(idx)
        if len(picked) >= top_n:
            break
    picked.sort()

    candidates = []
    for i in picked:
        candidates.append(
            {
                "start": round(float(starts[i]), 2),
                "end": round(float(ends[i]), 2),
                "score": round(float(score[i]), 4),
                "usable": True,
                "breakdown": {
                    "chat_rate": round(float(z_chat[i]), 4),
                    "emotes": round(float(z_emote[i]), 4),
                    "audio": round(float(z_audio[i]), 4),
                    "viewer_clips": round(float(z_clip[i]), 4),
                },
                "raw": {
                    "chat_rate": round(float(chat_rate[i]), 4),
                    "emotes": round(float(emote_raw[i]), 4),
                    "audio_rms_db": round(float(audio_rms[i]), 2),
                    "viewer_clips_weighted": round(float(clip_counts[i]), 4),
                },
            }
        )

    unusable_windows = [
        (float(starts[i]), float(ends[i]))
        for i in range(n_windows)
        if not usable[i]
    ]

    return {
        "vod_id": vod_id,
        "section_start": manifest["section_start"],
        "section_end": manifest["section_end"],
        "duration": dur,
        "window_s": window_s,
        "step_s": step_s,
        "shift_s": shift_s,
        "min_score": min_score,
        "muted_seconds_total": sum(me - ms for ms, me in muted),
        "signals": {
            "starts": [float(s) for s in starts],
            "ends": [float(e) for e in ends],
            "usable": [bool(u) for u in usable],
            "chat_rate": [float(v) for v in chat_rate],
            "emotes": [float(v) for v in emote_raw],
            "audio_rms_db": [float(v) for v in audio_rms],
            "viewer_clips_weighted": [float(v) for v in clip_counts],
            "z_chat": [float(v) for v in z_chat],
            "z_emote": [float(v) for v in z_emote],
            "z_audio": [float(v) for v in z_audio],
            "z_clip": [float(v) for v in z_clip],
            "score": [float(v) for v in score],
        },
        "candidates": candidates,
        "unusable_windows": unusable_windows,
    }


def write_outputs(vod_id: str, result: dict, plot: bool = False):
    vdir = ROOT / "data" / vod_id
    sig_path = vdir / "signals.csv"
    with open(sig_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["start", "end", "usable", "chat_rate", "emotes", "audio_rms_db",
             "viewer_clips_weighted", "z_chat", "z_emote", "z_audio",
             "z_clip", "score"]
        )
        sigs = result["signals"]
        n = len(sigs["starts"])
        for i in range(n):
            writer.writerow(
                [
                    round(sigs["starts"][i], 2),
                    round(sigs["ends"][i], 2),
                    int(sigs["usable"][i]),
                    round(sigs["chat_rate"][i], 4),
                    round(sigs["emotes"][i], 4),
                    round(sigs["audio_rms_db"][i], 2),
                    round(sigs["viewer_clips_weighted"][i], 4),
                    round(sigs["z_chat"][i], 4),
                    round(sigs["z_emote"][i], 4),
                    round(sigs["z_audio"][i], 4),
                    round(sigs["z_clip"][i], 4),
                    round(sigs["score"][i], 4),
                ]
            )

    cand_path = vdir / "candidates.json"
    out = {
        "vod_id": result["vod_id"],
        "section_start": result["section_start"],
        "section_end": result["section_end"],
        "duration": result["duration"],
        "shift_s": result["shift_s"],
        "min_score": result["min_score"],
        "muted_seconds_total": result["muted_seconds_total"],
        "unusable_windows": result["unusable_windows"],
        "candidates": result["candidates"],
    }
    cand_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    plot_path = None
    if plot:
        plot_path = vdir / "signals.png"
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            sigs = result["signals"]
            x = sigs["starts"]
            fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12, 8))
            axes[0].plot(x, sigs["score"], label="score", color="black")
            axes[0].set_ylabel("score")
            axes[0].legend()
            axes[1].plot(x, sigs["z_chat"], label="z chat_rate", color="tab:blue")
            axes[1].set_ylabel("z chat")
            axes[1].legend()
            axes[2].plot(x, sigs["z_emote"], label="z emotes", color="tab:orange")
            axes[2].set_ylabel("z emotes")
            axes[2].legend()
            axes[3].plot(x, sigs["z_audio"], label="z audio", color="tab:green")
            axes[3].set_ylabel("z audio")
            axes[3].legend()
            axes[4].plot(x, sigs["z_clip"], label="z viewer_clips", color="tab:red")
            axes[4].set_ylabel("z viewer_clips")
            axes[4].set_xlabel("start (s)")
            axes[4].legend()
            fig.suptitle(
                f"{vod_id} signals (shift={result['shift_s']}s, "
                f"min_score={result['min_score']})"
            )
            fig.tight_layout(rect=[0, 0.03, 1, 0.95])
            fig.savefig(plot_path, dpi=100)
            plt.close(fig)
        except Exception:
            plot_path = None

    return plot_path


def run(vod_id: str, shift_s: float = 8.0, plot: bool = False) -> int:
    cfg = load_config()
    logger = setup_logging("score")
    import time

    t0 = time.time()
    result = compute_signals(vod_id, cfg, shift_s=shift_s)
    plot_path = write_outputs(vod_id, result, plot=plot)
    runtime = time.time() - t0

    vdir = ROOT / "data" / vod_id
    print(f"[score] shift={shift_s}s min_score={result['min_score']} "
          f"runtime={runtime:.1f}s")
    print(f"[score] muted_seconds_total={result['muted_seconds_total']:.0f}s")
    print(f"[score] unusable_windows={len(result['unusable_windows'])}")
    print(f"[score] candidates: {len(result['candidates'])}")
    for c in result["candidates"]:
        b = c["breakdown"]
        print(
            f"  {c['start']:7.1f}-{c['end']:7.1f}s  score={c['score']:6.2f}  "
            f"chat={b['chat_rate']:6.2f} emo={b['emotes']:6.2f} "
            f"aud={b['audio']:6.2f} clip={b['viewer_clips']:6.2f}"
        )
    if plot_path:
        print(f"[score] plot -> {plot_path}")
    print(f"[score] signals.csv -> {vdir / 'signals.csv'}")
    print(f"[score] candidates.json -> {vdir / 'candidates.json'}")
    logger.info(
        "M2 done shift=%.1f runtime=%.1fs candidates=%d muted=%.0fs",
        shift_s, runtime, len(result["candidates"]), result["muted_seconds_total"],
    )
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="clipforge score", description="M2 moment scoring")
    p.add_argument("vod_id", help="VOD id to score")
    p.add_argument("--shift", type=float, default=8.0, help="chat time-shift seconds")
    p.add_argument("--plot", action="store_true", help="save signals.png plot")
    args = p.parse_args(argv)
    return run(args.vod_id, shift_s=args.shift, plot=args.plot)


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
