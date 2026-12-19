"""M3: Transcription (candidates only).

Transcribes each candidate window +/- 45 s with faster-whisper large-v3
(cuda/float16, word_timestamps=True, vad_filter=True, language="en").
Merges overlapping windows so nothing is transcribed twice. Loads the model
once and unloads any Ollama model from VRAM first.

Saves transcript_<n>.json with words and their absolute VOD-section times.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from .util import load_config, setup_logging, merge_apostrophes, unload_ollama, ROOT


def _merge_windows(candidates: list[dict], pad_s: float = 45.0,
                   duration: float = 0.0) -> list:
    """Merge candidate windows +/- pad_s into non-overlapping ranges."""
    spans = []
    for c in candidates:
        s = max(0.0, c["start"] - pad_s)
        e = c["end"] + pad_s
        if duration > 0:
            e = min(e, duration)
        spans.append((s, e))
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(m[0], m[1]) for m in merged]


def _invented(segment, sel: dict) -> bool:
    """Whisper's filler on non-speech ("Thanks for watching!"): both signals bad."""
    return (segment.no_speech_prob > sel.get("drop_no_speech_above", 0.6)
            and segment.avg_logprob < sel.get("drop_logprob_below", -0.7))


def run(vod_id: str) -> int:
    cfg = load_config()
    logger = setup_logging("transcribe")
    sel = cfg["selection"]
    model_name = sel.get("transcription_model", "large-v3")
    device = sel.get("transcription_device", "cuda")
    compute_type = sel.get("transcription_compute_type", "float16")
    vad_filter = sel.get("vad_filter", True)
    vad_params = sel.get("vad_parameters")

    from faster_whisper import WhisperModel

    # Unload Ollama from VRAM before loading the Whisper model.
    unload_ollama()

    vdir = ROOT / "data" / vod_id
    manifest = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
    section_start = manifest["section_start"]
    duration = manifest["section_duration"]

    candidates_path = vdir / "candidates.json"
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"]
    windows = _merge_windows(candidates, pad_s=45.0, duration=duration)

    wav_path = vdir / "audio16k.wav"
    if not wav_path.exists():
        from .score import extract_audio as _ea
        _ea(vod_id, wav_path)

    import soundfile as sf
    audio, sr = sf.read(str(wav_path), always_2d=False, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype("float32")

    t_load0 = time.perf_counter()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    load_s = time.perf_counter() - t_load0
    print(f"[transcribe] model {model_name} loaded on {device}/{compute_type} "
          f"in {load_s:.1f}s")

    total_audio_s = 0.0
    total_words = 0
    t_all0 = time.perf_counter()

    for i, (ws, we) in enumerate(windows, 1):
        seg = audio[int(ws * sr):int(we * sr)]
        total_audio_s += len(seg) / sr
        segments, info = model.transcribe(
            seg, word_timestamps=True, vad_filter=vad_filter,
            vad_parameters=vad_params, language="en",
            condition_on_previous_text=sel.get("condition_on_previous_text", True),
        )
        words = []
        for seg_obj in segments:
            if _invented(seg_obj, sel):
                print(f"[transcribe] dropped likely invented text: {seg_obj.text.strip()!r} "
                      f"(no_speech={seg_obj.no_speech_prob:.2f}, logprob={seg_obj.avg_logprob:.2f})")
                continue
            for w in (seg_obj.words or []):
                words.append({
                    "word": w.word.strip(),
                    "start": round(ws + w.start, 3),
                    "end": round(ws + w.end, 3),
                })
        words = merge_apostrophes(words)
        total_words += len(words)
        transcript = {
            "vod_id": vod_id,
            "window_index": i,
            "start": ws,
            "end": we,
            "language": getattr(info, "language", "en"),
            "words": words,
        }
        out_path = vdir / f"transcript_{i}.json"
        out_path.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
        print(f"[transcribe] window {i}/{len(windows)} {ws:.1f}s-{we:.1f}s "
              f"({we-ws:.1f}s audio) -> {out_path.name} ({len(words)} words)")

    runtime = time.perf_counter() - t_all0
    print(f"[transcribe] done: {len(windows)} windows, "
          f"{total_audio_s:.1f}s audio, {total_words} words, "
          f"runtime={runtime:.1f}s")
    logger.info("M3 done windows=%d audio=%.1fs words=%d runtime=%.1fs",
                len(windows), total_audio_s, total_words, runtime)
    return 0


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="clipforge transcribe", description="M3 transcription")
    p.add_argument("vod_id", help="VOD id to transcribe")
    args = p.parse_args(argv)
    return run(args.vod_id)


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
